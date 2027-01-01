//! A small deterministic DSL for building and running [`crate::Graph`]s.
//!
//! The language is line oriented; every command ends with `;`. The supported
//! commands are:
//!
//! ```text
//! create <alias> <node-kind>;
//! connect <source-alias>.<output-port> -> <destination-alias>.<input-port>;
//! set <alias>.<parameter> = <constant-expression>;
//! run;
//! output <alias>.<output-port>;
//! ```
//!
//! Constant expressions support integer/float literals, the arithmetic
//! operators `+ - * /` with conventional precedence, unary signs, parentheses
//! and aggregate literals:
//!
//! ```text
//! set a.value = 2 + 3 * (4 - 1);
//! set v.value = {1.0, 2.0, 3.0};       // vec2/vec3/quaternion/mat4 by arity
//! ```
//!
//! All limits are enforced before allocation-heavy work. Parse diagnostics
//! carry byte offsets into the original source; build/execution diagnostics
//! keep the offset of the originating statement and, where useful, the exact
//! token. Execution builds a private graph and only returns it on success, so
//! a failed program never exposes a partially mutated graph.

use std::collections::BTreeMap;
use std::fmt;

use crate::factory::NodeFactory;
use crate::nodes::register_core_kernels;
use crate::{Executor, Graph, NodeId, Value};

/// Maximum accepted source size in bytes.
pub const MAX_DSL_SOURCE_BYTES: usize = 1024 * 1024;
/// Maximum number of tokens in one program.
pub const MAX_DSL_TOKENS: usize = 65_536;
/// Maximum number of statements in one program.
pub const MAX_DSL_STATEMENTS: usize = 16_384;
/// Maximum identifier length in Unicode scalar values.
pub const MAX_DSL_IDENTIFIER_CHARS: usize = 128;
/// Maximum string literal length in bytes.
pub const MAX_DSL_STRING_BYTES: usize = 16 * 1024;
/// Maximum nesting depth for parenthesised expressions and aggregate literals.
pub const MAX_DSL_DEPTH: usize = 128;
/// Maximum number of node aliases (`create` statements) in one program.
///
/// This is the script-level complexity budget; the engine graph itself allows
/// up to [`crate::MAX_GRAPH_NODES`] nodes. The limit is an initial boundary and
/// can be raised independently when larger scripts become a supported workflow.
pub const MAX_DSL_ALIASES: usize = 1024;

/// Byte offset in the original source.
pub type DslPosition = usize;

/// Typed DSL errors with source positions where applicable.
#[derive(Clone, Debug, PartialEq)]
pub enum DslError {
    /// Source exceeds the maximum DSL source size.
    SourceTooLarge {
        /// Actual source size in bytes.
        size: usize,
        /// Maximum accepted source size in bytes.
        limit: usize,
    },
    /// Token count exceeds the limit.
    TooManyTokens {
        /// Actual token count.
        count: usize,
        /// Maximum accepted token count.
        limit: usize,
    },
    /// Statement count exceeds the limit.
    TooManyStatements {
        /// Actual statement count.
        count: usize,
        /// Maximum accepted statement count.
        limit: usize,
    },
    /// Lexer encountered an unsupported character.
    UnexpectedCharacter {
        /// Byte offset of the character.
        position: DslPosition,
        /// Unexpected character.
        character: char,
    },
    /// String literal is not terminated before end of input.
    UnterminatedString {
        /// Byte offset where the string literal starts.
        position: DslPosition,
    },
    /// Parser encountered an unexpected token.
    UnexpectedToken {
        /// Byte offset of the token.
        position: DslPosition,
        /// Token or construct that was expected.
        expected: &'static str,
        /// Token text that was found.
        found: String,
    },
    /// Parser reached end of input while expecting more.
    UnexpectedEof {
        /// Byte offset of the end of input.
        position: DslPosition,
        /// Token or construct that was expected.
        expected: &'static str,
    },
    /// Numeric literal is invalid or non-finite.
    InvalidNumber {
        /// Byte offset of the literal.
        position: DslPosition,
    },
    /// Identifier is invalid or too long.
    InvalidIdentifier {
        /// Byte offset of the identifier.
        position: DslPosition,
    },
    /// String literal exceeds the maximum byte length.
    StringTooLarge {
        /// Byte offset of the literal.
        position: DslPosition,
        /// Actual string length in bytes.
        size: usize,
        /// Maximum allowed string length in bytes.
        limit: usize,
    },
    /// Identifier exceeds the maximum length.
    IdentifierTooLong {
        /// Byte offset of the identifier.
        position: DslPosition,
        /// Actual identifier length in characters.
        size: usize,
        /// Maximum allowed identifier length in characters.
        limit: usize,
    },
    /// Alias is declared more than once.
    DuplicateAlias {
        /// Byte offset of the declaration.
        position: DslPosition,
        /// Duplicated alias name.
        alias: String,
    },
    /// Referenced alias is not declared.
    UnknownAlias {
        /// Byte offset of the reference.
        position: DslPosition,
        /// Unknown alias name.
        alias: String,
    },
    /// Referenced node kind is unknown.
    UnknownNode {
        /// Byte offset of the statement.
        position: DslPosition,
        /// Unknown node kind name.
        name: String,
    },
    /// Port index is out of range for a node.
    InvalidPort {
        /// Byte offset of the port reference.
        position: DslPosition,
        /// Alias of the node.
        node: String,
        /// Requested port index.
        port: usize,
        /// Number of ports available on the node.
        available: usize,
    },
    /// Program requires a `run` statement before output.
    MissingRun {
        /// Byte offset of the statement.
        position: DslPosition,
    },
    /// Requested output port has no result.
    NoResult {
        /// Byte offset of the output statement.
        position: DslPosition,
        /// Alias of the node.
        node: String,
        /// Port index without a result value.
        port: usize,
    },
    /// Numeric value is NaN or infinite.
    NonFiniteValue {
        /// Byte offset of the literal.
        position: DslPosition,
    },
    /// Expression or aggregate nesting exceeds the depth limit.
    NestingTooDeep {
        /// Byte offset where the limit was exceeded.
        position: DslPosition,
        /// Maximum allowed nesting depth.
        limit: usize,
    },
    /// Constant expression is invalid: type mismatch, division by zero or overflow.
    InvalidExpression {
        /// Byte offset of the expression or operator.
        position: DslPosition,
        /// Human readable reason in Russian.
        reason: String,
    },
    /// String literal contains an unknown escape sequence.
    InvalidEscape {
        /// Byte offset of the backslash starting the escape.
        position: DslPosition,
        /// Character following the backslash.
        character: char,
    },
    /// Program declares more node aliases than the script limit allows.
    TooManyAliases {
        /// Byte offset of the offending `create` statement.
        position: DslPosition,
        /// Alias count after the rejected declaration.
        count: usize,
        /// Maximum allowed alias count.
        limit: usize,
    },
    /// Output was requested after the graph changed since the last `run`.
    StaleResults {
        /// Byte offset of the output statement.
        position: DslPosition,
    },
    /// Source and destination port types are incompatible.
    PortTypeMismatch {
        /// Byte offset of the connect statement.
        position: DslPosition,
        /// Declared source port type.
        source_type: String,
        /// Declared destination port type.
        destination_type: String,
    },
    /// Graph construction failed.
    Graph(String),
    /// Program execution failed.
    Execution(String),
    /// Node factory registration failed.
    Factory(String),
}

impl fmt::Display for DslError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(message) => write!(f, "ошибка графа: {message}"),
            Self::Execution(message) => write!(f, "ошибка выполнения: {message}"),
            Self::Factory(message) => write!(f, "ошибка фабрики: {message}"),
            Self::SourceTooLarge { size, limit } => {
                write!(f, "исходник слишком большой: {size} байт, лимит {limit}")
            }
            other => other.fmt_positional_error(f),
        }
    }
}

impl DslError {
    fn fmt_positional_error(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceTooLarge { .. } => Ok(()),
            Self::TooManyTokens { .. }
            | Self::TooManyStatements { .. }
            | Self::StringTooLarge { .. }
            | Self::IdentifierTooLong { .. }
            | Self::TooManyAliases { .. } => self.fmt_limits(f),
            Self::UnexpectedCharacter { .. }
            | Self::UnterminatedString { .. }
            | Self::InvalidEscape { .. } => self.fmt_lexer(f),
            Self::UnexpectedToken { .. }
            | Self::UnexpectedEof { .. }
            | Self::InvalidNumber { .. }
            | Self::InvalidIdentifier { .. }
            | Self::NestingTooDeep { .. } => self.fmt_parser(f),
            Self::DuplicateAlias { .. }
            | Self::UnknownAlias { .. }
            | Self::UnknownNode { .. }
            | Self::InvalidPort { .. }
            | Self::MissingRun { .. }
            | Self::NoResult { .. }
            | Self::NonFiniteValue { .. }
            | Self::InvalidExpression { .. }
            | Self::StaleResults { .. }
            | Self::PortTypeMismatch { .. } => self.fmt_semantic(f),
            Self::Graph(message) | Self::Execution(message) | Self::Factory(message) => {
                write!(f, "{message}")
            }
        }
    }

    fn fmt_limits(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyTokens { count, limit } => {
                write!(f, "слишком много токенов: {count}, лимит {limit}")
            }
            Self::TooManyStatements { count, limit } => {
                write!(f, "слишком много команд: {count}, лимит {limit}")
            }
            Self::StringTooLarge {
                position,
                size,
                limit,
            } => {
                write!(
                    f,
                    "позиция {position}: строка слишком длинная: {size}, лимит {limit}"
                )
            }
            Self::IdentifierTooLong {
                position,
                size,
                limit,
            } => {
                write!(
                    f,
                    "позиция {position}: идентификатор слишком длинный: {size}, лимит {limit}"
                )
            }
            Self::TooManyAliases {
                position,
                count,
                limit,
            } => {
                write!(
                    f,
                    "позиция {position}: слишком много псевдонимов узлов: {count}, лимит {limit}"
                )
            }
            _ => Ok(()),
        }
    }

    fn fmt_lexer(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedCharacter {
                position,
                character,
            } => {
                write!(f, "позиция {position}: неожиданный символ '{character}'")
            }
            Self::UnterminatedString { position } => {
                write!(f, "позиция {position}: незакрытая строка")
            }
            Self::InvalidEscape {
                position,
                character,
            } => {
                write!(
                    f,
                    "позиция {position}: неизвестная escape-последовательность '\\{character}'"
                )
            }
            _ => Ok(()),
        }
    }

    fn fmt_parser(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedToken {
                position,
                expected,
                found,
            } => {
                write!(
                    f,
                    "позиция {position}: ожидалось {expected}, найдено {found}"
                )
            }
            Self::UnexpectedEof { position, expected } => {
                write!(
                    f,
                    "позиция {position}: ожидалось {expected}, достигнут конец ввода"
                )
            }
            Self::InvalidNumber { position } => {
                write!(f, "позиция {position}: некорректное число")
            }
            Self::InvalidIdentifier { position } => {
                write!(f, "позиция {position}: некорректный идентификатор")
            }
            Self::NestingTooDeep { position, limit } => {
                write!(
                    f,
                    "позиция {position}: вложенность выражений/агрегатов слишком большая, лимит {limit}"
                )
            }
            _ => Ok(()),
        }
    }

    fn fmt_semantic(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateAlias { position, alias } => {
                write!(f, "позиция {position}: повторный псевдоним '{alias}'")
            }
            Self::UnknownAlias { position, alias } => {
                write!(f, "позиция {position}: неизвестный псевдоним '{alias}'")
            }
            Self::UnknownNode { position, name } => {
                write!(f, "позиция {position}: неизвестный узел '{name}'")
            }
            Self::InvalidPort {
                position,
                node,
                port,
                available,
            } => {
                write!(
                    f,
                    "позиция {position}: порт {port} недоступен для '{node}' (доступно {available})"
                )
            }
            Self::MissingRun { position } => {
                write!(f, "позиция {position}: сначала выполните команду run")
            }
            Self::NoResult {
                position,
                node,
                port,
            } => {
                write!(
                    f,
                    "позиция {position}: нет результата для '{node}' порт {port}"
                )
            }
            Self::NonFiniteValue { position } => {
                write!(f, "позиция {position}: значение должно быть конечным")
            }
            Self::InvalidExpression { position, reason } => {
                write!(f, "позиция {position}: некорректное выражение: {reason}")
            }
            Self::StaleResults { position } => {
                write!(
                    f,
                    "позиция {position}: граф изменён после последнего run; повторите run перед output"
                )
            }
            Self::PortTypeMismatch {
                position,
                source_type,
                destination_type,
            } => {
                write!(
                    f,
                    "позиция {position}: несовместимые типы портов: {source_type} -> {destination_type}"
                )
            }
            _ => Ok(()),
        }
    }
}

impl std::error::Error for DslError {}

/// A parsed DSL program.
#[derive(Clone, Debug, PartialEq)]
pub struct DslProgram {
    /// Statements of the program in source order.
    pub statements: Vec<Statement>,
}

/// One DSL statement.
#[derive(Clone, Debug, PartialEq)]
pub enum Statement {
    /// Create a node of the given kind and bind it to an alias.
    Create {
        /// Unique node alias.
        alias: String,
        /// Registered node kind name.
        kind: String,
    },
    /// Connect a source output port to a destination input port.
    Connect {
        /// Source node alias.
        source: String,
        /// Source output port index.
        source_port: usize,
        /// Destination node alias.
        destination: String,
        /// Destination input port index.
        destination_port: usize,
    },
    /// Set a parameter on a node alias.
    Set {
        /// Target node alias.
        alias: String,
        /// Parameter name.
        parameter: String,
        /// Parameter value.
        value: Value,
    },
    /// Execute the constructed graph.
    Run,
    /// Expose a node output port as a named result.
    Output {
        /// Node alias.
        alias: String,
        /// Output port index.
        port: usize,
    },
}

/// Result of running a program.
#[derive(Clone, Debug)]
pub struct DslRunResult {
    /// Constructed and executed graph.
    pub graph: Graph,
    /// Named output values keyed by `alias.port`.
    pub outputs: BTreeMap<String, Value>,
}

/// Compatibility wrapper for callers that prefer a type name.
pub struct Dsl;

impl Dsl {
    /// Parse DSL source into a validated program.
    pub fn parse(source: &str) -> Result<DslProgram, DslError> {
        parse(source)
    }

    /// Parse and execute a DSL program using the built-in core node factory.
    pub fn run(source: &str) -> Result<DslRunResult, DslError> {
        run(source)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Ident(String),
    Number(String),
    String(String),
    Semicolon,
    Dot,
    Equals,
    Arrow,
    LeftParen,
    RightParen,
    Comma,
    LeftBrace,
    RightBrace,
    Plus,
    Minus,
    Star,
    Slash,
}

#[derive(Clone, Debug)]
struct LexedToken {
    token: Token,
    position: DslPosition,
}

/// Source positions of the semantic elements of one statement.
///
/// Every field is a byte offset; zero is also the fallback for programs
/// constructed directly through the public API (which carry no source).
#[derive(Clone, Copy, Debug, Default)]
struct StmtPos {
    /// First token of the statement.
    start: DslPosition,
    /// Primary alias: create alias, connect source, set/output alias.
    alias: DslPosition,
    /// Secondary alias: connect destination.
    alias2: DslPosition,
    /// Node kind in a create statement.
    kind: DslPosition,
    /// Parameter name in a set statement.
    parameter: DslPosition,
    /// Primary port: connect source port or output port.
    port: DslPosition,
    /// Secondary port: connect destination port.
    port2: DslPosition,
    /// Start of the value expression in a set statement.
    value: DslPosition,
}

/// A public statement paired with its source positions.
#[derive(Clone, Debug)]
struct Located {
    statement: Statement,
    pos: StmtPos,
}

/// Parse DSL source into a program, enforcing source, token, and statement limits.
pub fn parse(source: &str) -> Result<DslProgram, DslError> {
    let statements = parse_located(source)?
        .into_iter()
        .map(Located::into_statement)
        .collect();
    Ok(DslProgram { statements })
}

/// Parse, build, and execute a DSL program with core kernels registered.
pub fn run(source: &str) -> Result<DslRunResult, DslError> {
    let statements = parse_located(source)?;
    let mut factory = NodeFactory::new();
    factory
        .register_core()
        .map_err(|error| DslError::Factory(error.to_string()))?;
    Execution::new(&factory).execute(&statements)
}

fn parse_located(source: &str) -> Result<Vec<Located>, DslError> {
    if source.len() > MAX_DSL_SOURCE_BYTES {
        return Err(DslError::SourceTooLarge {
            size: source.len(),
            limit: MAX_DSL_SOURCE_BYTES,
        });
    }

    let tokens = lex(source)?;
    if tokens.len() > MAX_DSL_TOKENS {
        return Err(DslError::TooManyTokens {
            count: tokens.len(),
            limit: MAX_DSL_TOKENS,
        });
    }

    let mut parser = Parser {
        tokens: &tokens,
        index: 0,
        source_len: source.len(),
        nesting: 0,
    };
    let mut statements = Vec::new();
    while parser.index < parser.tokens.len() {
        if statements.len() >= MAX_DSL_STATEMENTS {
            return Err(DslError::TooManyStatements {
                count: statements.len() + 1,
                limit: MAX_DSL_STATEMENTS,
            });
        }
        statements.push(parser.parse_statement()?);
    }
    Ok(statements)
}

impl Located {
    fn into_statement(self) -> Statement {
        self.statement
    }

    /// Wrap a public statement with zero (unknown) source positions.
    fn from_public(statement: &Statement) -> Self {
        Self {
            statement: statement.clone(),
            pos: StmtPos::default(),
        }
    }
}

impl DslProgram {
    /// Execute the program against the supplied node factory and return graph outputs.
    pub fn execute(&self, factory: &NodeFactory) -> Result<DslRunResult, DslError> {
        let located: Vec<Located> = self.statements.iter().map(Located::from_public).collect();
        Execution::new(factory).execute(&located)
    }
}

/// Mutable build/execute state for one program run.
///
/// The graph is private to the execution and is only moved into the successful
/// [`DslRunResult`]; an early error drops the partially built graph.
struct Execution<'a> {
    factory: &'a NodeFactory,
    graph: Graph,
    aliases: BTreeMap<String, NodeId>,
    last_results: Option<BTreeMap<NodeId, Vec<Value>>>,
    outputs: BTreeMap<String, Value>,
    /// Number of successful graph mutations since the start.
    mutations: u64,
    /// Mutation generation captured by the latest successful `run`.
    run_generation: Option<u64>,
}

impl<'a> Execution<'a> {
    fn new(factory: &'a NodeFactory) -> Self {
        Self {
            factory,
            graph: Graph::new(),
            aliases: BTreeMap::new(),
            last_results: None,
            outputs: BTreeMap::new(),
            mutations: 0,
            run_generation: None,
        }
    }

    fn execute(mut self, statements: &[Located]) -> Result<DslRunResult, DslError> {
        for located in statements {
            self.apply(located)?;
        }
        Ok(DslRunResult {
            graph: self.graph,
            outputs: self.outputs,
        })
    }

    fn apply(&mut self, located: &Located) -> Result<(), DslError> {
        let pos = &located.pos;
        match &located.statement {
            Statement::Create { alias, kind } => self.create_node(alias, kind, pos),
            Statement::Connect {
                source,
                source_port,
                destination,
                destination_port,
            } => self.connect(source, *source_port, destination, *destination_port, pos),
            Statement::Set {
                alias,
                parameter,
                value,
            } => self.set_parameter(alias, parameter, value, pos),
            Statement::Run => self.run_graph(pos.start),
            Statement::Output { alias, port } => self.output(alias, *port, pos),
        }
    }

    fn create_node(&mut self, alias: &str, kind: &str, pos: &StmtPos) -> Result<(), DslError> {
        if self.aliases.contains_key(alias) {
            return Err(DslError::DuplicateAlias {
                position: pos.alias,
                alias: alias.to_owned(),
            });
        }
        if self.aliases.len() >= MAX_DSL_ALIASES {
            return Err(DslError::TooManyAliases {
                position: pos.start,
                count: self.aliases.len().saturating_add(1),
                limit: MAX_DSL_ALIASES,
            });
        }
        let node = self
            .factory
            .create(kind)
            .map_err(|_| DslError::UnknownNode {
                position: pos.kind,
                name: kind.to_owned(),
            })?;
        let id = self
            .graph
            .add_node(node)
            .map_err(|error| DslError::Graph(format!("позиция {}: {error}", pos.start)))?;
        self.aliases.insert(alias.to_owned(), id);
        self.mutations = self.mutations.saturating_add(1);
        Ok(())
    }

    fn connect(
        &mut self,
        source: &str,
        source_port: usize,
        destination: &str,
        destination_port: usize,
        pos: &StmtPos,
    ) -> Result<(), DslError> {
        let source_id = alias_id(&self.aliases, source, pos.alias)?;
        let destination_id = alias_id(&self.aliases, destination, pos.alias2)?;
        let source_node = self
            .graph
            .node(source_id)
            .ok_or_else(|| DslError::UnknownAlias {
                position: pos.alias,
                alias: source.to_owned(),
            })?;
        let destination_node =
            self.graph
                .node(destination_id)
                .ok_or_else(|| DslError::UnknownAlias {
                    position: pos.alias2,
                    alias: destination.to_owned(),
                })?;
        let source_types = source_node.output_types();
        if source_port >= source_types.len() {
            return Err(DslError::InvalidPort {
                position: pos.port,
                node: source.to_owned(),
                port: source_port,
                available: source_types.len(),
            });
        }
        let destination_types = destination_node.input_types();
        if destination_port >= destination_types.len() {
            return Err(DslError::InvalidPort {
                position: pos.port2,
                node: destination.to_owned(),
                port: destination_port,
                available: destination_types.len(),
            });
        }
        let source_type = source_types[source_port].clone();
        let destination_type = destination_types[destination_port].clone();
        if source_type != destination_type {
            return Err(DslError::PortTypeMismatch {
                position: pos.start,
                source_type,
                destination_type,
            });
        }
        self.graph
            .connect(crate::Connection {
                source: source_id,
                source_port: source_port as u32,
                destination: destination_id,
                destination_port: destination_port as u32,
            })
            .map_err(|error| DslError::Graph(format!("позиция {}: {error}", pos.start)))?;
        self.mutations = self.mutations.saturating_add(1);
        Ok(())
    }

    fn set_parameter(
        &mut self,
        alias: &str,
        parameter: &str,
        value: &Value,
        pos: &StmtPos,
    ) -> Result<(), DslError> {
        if parameter.is_empty() || parameter.chars().any(char::is_control) {
            return Err(DslError::InvalidIdentifier {
                position: pos.parameter,
            });
        }
        value
            .validate_finite()
            .map_err(|_| DslError::NonFiniteValue {
                position: pos.value,
            })?;
        let id = alias_id(&self.aliases, alias, pos.alias)?;
        let node = self
            .graph
            .node_mut(id)
            .ok_or_else(|| DslError::UnknownAlias {
                position: pos.alias,
                alias: alias.to_owned(),
            })?;
        node.try_set_parameter(parameter.to_owned(), value.clone())
            .map_err(|error| DslError::Graph(format!("позиция {}: {error}", pos.start)))?;
        self.mutations = self.mutations.saturating_add(1);
        Ok(())
    }

    fn run_graph(&mut self, position: DslPosition) -> Result<(), DslError> {
        let mut executor = Executor::new(&self.graph);
        register_core_kernels(&mut executor);
        let results = executor
            .run()
            .map_err(|error| DslError::Execution(format!("позиция {position}: {error}")))?;
        self.last_results = Some(results);
        self.run_generation = Some(self.mutations);
        Ok(())
    }

    fn output(&mut self, alias: &str, port: usize, pos: &StmtPos) -> Result<(), DslError> {
        if self.last_results.is_none() {
            return Err(DslError::MissingRun {
                position: pos.start,
            });
        }
        if self.run_generation != Some(self.mutations) {
            return Err(DslError::StaleResults {
                position: pos.start,
            });
        }
        let id = alias_id(&self.aliases, alias, pos.alias)?;
        let value = {
            let results = self.last_results.as_ref().ok_or(DslError::MissingRun {
                position: pos.start,
            })?;
            let values = results.get(&id).ok_or_else(|| DslError::NoResult {
                position: pos.start,
                node: alias.to_owned(),
                port,
            })?;
            if port >= values.len() {
                return Err(DslError::InvalidPort {
                    position: pos.port,
                    node: alias.to_owned(),
                    port,
                    available: values.len(),
                });
            }
            values[port].clone()
        };
        self.outputs.insert(format!("{alias}.{port}"), value);
        Ok(())
    }
}

fn alias_id(
    aliases: &BTreeMap<String, NodeId>,
    alias: &str,
    position: DslPosition,
) -> Result<NodeId, DslError> {
    aliases
        .get(alias)
        .copied()
        .ok_or_else(|| DslError::UnknownAlias {
            position,
            alias: alias.to_owned(),
        })
}

fn lex(source: &str) -> Result<Vec<LexedToken>, DslError> {
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < source.len() {
        let ch = source[index..]
            .chars()
            .next()
            .ok_or(DslError::UnexpectedCharacter {
                position: index,
                character: '\0',
            })?;
        if ch.is_whitespace() {
            index += ch.len_utf8();
            continue;
        }
        if ch == '"' {
            let (token, next) = lex_string(source, index)?;
            push_token(&mut tokens, token, index)?;
            index = next;
            continue;
        }
        if is_identifier_start(ch) {
            let (token, next) = lex_identifier(source, index)?;
            push_token(&mut tokens, token, index)?;
            index = next;
            continue;
        }
        if ch.is_ascii_digit() {
            let (token, next) = lex_number(source, index)?;
            push_token(&mut tokens, token, index)?;
            index = next;
            continue;
        }

        // Every arm below consumes ASCII punctuation. Multi-byte characters
        // reach the wildcard and are reported without slicing mid-character.
        let (token, step) = match ch {
            ';' => (Token::Semicolon, ch.len_utf8()),
            '.' => (Token::Dot, ch.len_utf8()),
            '=' => (Token::Equals, ch.len_utf8()),
            '(' => (Token::LeftParen, ch.len_utf8()),
            ')' => (Token::RightParen, ch.len_utf8()),
            ',' => (Token::Comma, ch.len_utf8()),
            '{' => (Token::LeftBrace, ch.len_utf8()),
            '}' => (Token::RightBrace, ch.len_utf8()),
            '+' => (Token::Plus, ch.len_utf8()),
            '*' => (Token::Star, ch.len_utf8()),
            '/' => (Token::Slash, ch.len_utf8()),
            '-' => {
                if source[index..].starts_with("->") {
                    (Token::Arrow, 2)
                } else {
                    (Token::Minus, ch.len_utf8())
                }
            }
            _ => {
                return Err(DslError::UnexpectedCharacter {
                    position: index,
                    character: ch,
                })
            }
        };
        push_token(&mut tokens, token, index)?;
        index += step;
    }
    Ok(tokens)
}

/// Append a token and enforce the token budget as tokens are produced.
fn push_token(
    tokens: &mut Vec<LexedToken>,
    token: Token,
    position: DslPosition,
) -> Result<(), DslError> {
    tokens.push(LexedToken { token, position });
    if tokens.len() > MAX_DSL_TOKENS {
        return Err(DslError::TooManyTokens {
            count: tokens.len(),
            limit: MAX_DSL_TOKENS,
        });
    }
    Ok(())
}

fn lex_string(source: &str, start: usize) -> Result<(Token, usize), DslError> {
    let mut index = start + '"'.len_utf8();
    let mut value = String::new();
    loop {
        if index >= source.len() {
            return Err(DslError::UnterminatedString { position: start });
        }
        let current = source[index..]
            .chars()
            .next()
            .ok_or(DslError::UnterminatedString { position: start })?;
        if current == '"' {
            index += current.len_utf8();
            break;
        }
        if current == '\\' {
            let escape_position = index;
            index += current.len_utf8();
            if index >= source.len() {
                return Err(DslError::UnterminatedString { position: start });
            }
            let escaped = source[index..]
                .chars()
                .next()
                .ok_or(DslError::UnterminatedString { position: start })?;
            let decoded = match escaped {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '0' => '\0',
                '"' => '"',
                '\\' => '\\',
                other => {
                    return Err(DslError::InvalidEscape {
                        position: escape_position,
                        character: other,
                    })
                }
            };
            if value.len() + decoded.len_utf8() > MAX_DSL_STRING_BYTES {
                return Err(DslError::StringTooLarge {
                    position: start,
                    size: value.len() + decoded.len_utf8(),
                    limit: MAX_DSL_STRING_BYTES,
                });
            }
            value.push(decoded);
            index += escaped.len_utf8();
            continue;
        }
        if value.len() + current.len_utf8() > MAX_DSL_STRING_BYTES {
            return Err(DslError::StringTooLarge {
                position: start,
                size: value.len() + current.len_utf8(),
                limit: MAX_DSL_STRING_BYTES,
            });
        }
        value.push(current);
        index += current.len_utf8();
    }
    Ok((Token::String(value), index))
}

fn lex_identifier(source: &str, start: usize) -> Result<(Token, usize), DslError> {
    let mut index = start;
    let mut value = String::new();
    while index < source.len() {
        let current = source[index..]
            .chars()
            .next()
            .ok_or(DslError::InvalidIdentifier { position: start })?;
        if !is_identifier_continue(current) {
            break;
        }
        if value.chars().count() >= MAX_DSL_IDENTIFIER_CHARS {
            return Err(DslError::IdentifierTooLong {
                position: start,
                size: value.chars().count() + 1,
                limit: MAX_DSL_IDENTIFIER_CHARS,
            });
        }
        value.push(current);
        index += current.len_utf8();
    }
    if value.is_empty() {
        return Err(DslError::InvalidIdentifier { position: start });
    }
    Ok((Token::Ident(value), index))
}

/// Scan one unsigned numeric literal.
///
/// Signs are lexed as separate operator tokens so that `1-2` and `->` are
/// unambiguous; the expression parser applies unary signs.
fn lex_number(source: &str, start: usize) -> Result<(Token, usize), DslError> {
    let bytes = source.as_bytes();
    let mut index = start;
    while index < source.len() && bytes[index].is_ascii_digit() {
        index += 1;
    }
    // Optional fraction. A trailing dot is accepted (`1.` == `1.0`).
    if index < source.len() && bytes[index] == b'.' {
        index += 1;
        while index < source.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    }
    // Optional exponent with its own sign.
    if index < source.len() && (bytes[index] == b'e' || bytes[index] == b'E') {
        let mut exponent_end = index + 1;
        if exponent_end < source.len()
            && (bytes[exponent_end] == b'+' || bytes[exponent_end] == b'-')
        {
            exponent_end += 1;
        }
        if exponent_end < source.len() && bytes[exponent_end].is_ascii_digit() {
            index = exponent_end;
            while index < source.len() && bytes[index].is_ascii_digit() {
                index += 1;
            }
        } else {
            return Err(DslError::InvalidNumber { position: start });
        }
    }
    let text = source
        .get(start..index)
        .ok_or(DslError::InvalidNumber { position: start })?;
    Ok((Token::Number(text.to_owned()), index))
}

struct Parser<'a> {
    tokens: &'a [LexedToken],
    index: usize,
    source_len: usize,
    nesting: usize,
}

impl Parser<'_> {
    fn parse_statement(&mut self) -> Result<Located, DslError> {
        let token = self.peek().ok_or(DslError::UnexpectedEof {
            position: self.source_len,
            expected: "команда",
        })?;
        let start = token.position;
        match &token.token {
            Token::Ident(keyword) if keyword == "create" => self.parse_create(start),
            Token::Ident(keyword) if keyword == "connect" => self.parse_connect(start),
            Token::Ident(keyword) if keyword == "set" => self.parse_set(start),
            Token::Ident(keyword) if keyword == "run" => {
                self.index += 1;
                self.expect(Token::Semicolon, "';'")?;
                Ok(Located {
                    statement: Statement::Run,
                    pos: StmtPos {
                        start,
                        ..StmtPos::default()
                    },
                })
            }
            Token::Ident(keyword) if keyword == "output" => self.parse_output(start),
            _ => Err(DslError::UnexpectedToken {
                position: start,
                expected: "команду create/connect/set/run/output",
                found: token_description(token),
            }),
        }
    }

    fn parse_create(&mut self, start: DslPosition) -> Result<Located, DslError> {
        self.index += 1;
        let (alias, alias_pos) = self.expect_ident("псевдоним")?;
        let (kind, kind_pos) = self.expect_ident("имя узла")?;
        self.expect(Token::Semicolon, "';'")?;
        Ok(Located {
            statement: Statement::Create { alias, kind },
            pos: StmtPos {
                start,
                alias: alias_pos,
                kind: kind_pos,
                ..StmtPos::default()
            },
        })
    }

    fn parse_connect(&mut self, start: DslPosition) -> Result<Located, DslError> {
        self.index += 1;
        let (source, source_pos) = self.expect_ident("псевдоним источника")?;
        self.expect(Token::Dot, "'.'")?;
        let (source_port, source_port_pos) = self.expect_usize("порт источника")?;
        self.expect(Token::Arrow, "'->'")?;
        let (destination, destination_pos) = self.expect_ident("псевдоним приёмника")?;
        self.expect(Token::Dot, "'.'")?;
        let (destination_port, destination_port_pos) = self.expect_usize("порт приёмника")?;
        self.expect(Token::Semicolon, "';'")?;
        Ok(Located {
            statement: Statement::Connect {
                source,
                source_port,
                destination,
                destination_port,
            },
            pos: StmtPos {
                start,
                alias: source_pos,
                alias2: destination_pos,
                port: source_port_pos,
                port2: destination_port_pos,
                ..StmtPos::default()
            },
        })
    }

    fn parse_set(&mut self, start: DslPosition) -> Result<Located, DslError> {
        self.index += 1;
        let (alias, alias_pos) = self.expect_ident("псевдоним узла")?;
        self.expect(Token::Dot, "'.'")?;
        let (parameter, parameter_pos) = self.expect_ident("имя параметра")?;
        self.expect(Token::Equals, "'='")?;
        let value_pos = self.peek().map_or(start, |token| token.position);
        let value = self.parse_expression()?;
        self.expect(Token::Semicolon, "';'")?;
        Ok(Located {
            statement: Statement::Set {
                alias,
                parameter,
                value,
            },
            pos: StmtPos {
                start,
                alias: alias_pos,
                parameter: parameter_pos,
                value: value_pos,
                ..StmtPos::default()
            },
        })
    }

    fn parse_output(&mut self, start: DslPosition) -> Result<Located, DslError> {
        self.index += 1;
        let (alias, alias_pos) = self.expect_ident("псевдоним узла")?;
        self.expect(Token::Dot, "'.'")?;
        let (port, port_pos) = self.expect_usize("порт вывода")?;
        self.expect(Token::Semicolon, "';'")?;
        Ok(Located {
            statement: Statement::Output { alias, port },
            pos: StmtPos {
                start,
                alias: alias_pos,
                port: port_pos,
                ..StmtPos::default()
            },
        })
    }

    // ----- Constant expression grammar -------------------------------------
    //
    // expression   := additive
    // additive     := multiplicative (('+' | '-') multiplicative)*
    // multiplicative:= unary (('*' | '/') unary)*
    // unary        := ('+' | '-') unary | primary
    // primary      := number | string | true | false | '(' expression ')'
    //                 | '{' expression (',' expression)* [','] '}'

    fn parse_expression(&mut self) -> Result<Value, DslError> {
        self.parse_additive()
    }

    fn parse_additive(&mut self) -> Result<Value, DslError> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let operation = self.peek().and_then(|token| match token.token {
                Token::Plus => Some(('+', token.position)),
                Token::Minus => Some(('-', token.position)),
                _ => None,
            });
            let Some((operator, operator_pos)) = operation else {
                break;
            };
            self.index += 1;
            let right = self.parse_multiplicative()?;
            left = apply_binary(operator, left, right, operator_pos)?;
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<Value, DslError> {
        let mut left = self.parse_unary()?;
        loop {
            let operation = self.peek().and_then(|token| match token.token {
                Token::Star => Some(('*', token.position)),
                Token::Slash => Some(('/', token.position)),
                _ => None,
            });
            let Some((operator, operator_pos)) = operation else {
                break;
            };
            self.index += 1;
            let right = self.parse_unary()?;
            left = apply_binary(operator, left, right, operator_pos)?;
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Value, DslError> {
        let token = self.peek().ok_or(DslError::UnexpectedEof {
            position: self.source_len,
            expected: "значение",
        })?;
        match &token.token {
            Token::Minus => {
                let operator_pos = token.position;
                self.index += 1;
                // Signed integer literal fast path keeps i64::MIN representable,
                // mirroring Rust's own literal negation rule.
                let signed_integer = match self.peek().map(|next| (&next.token, next.position)) {
                    Some((Token::Number(text), number_pos)) if !is_float_literal(text) => {
                        Some((text.clone(), number_pos))
                    }
                    _ => None,
                };
                if let Some((text, number_pos)) = signed_integer {
                    self.index += 1;
                    let signed = format!("-{text}");
                    let value = signed.parse::<i64>().map_err(|_| DslError::InvalidNumber {
                        position: number_pos,
                    })?;
                    return Ok(Value::Integer(value));
                }
                let value = self.parse_unary()?;
                negate_value(value, operator_pos)
            }
            Token::Plus => {
                let operator_pos = token.position;
                self.index += 1;
                let value = self.parse_unary()?;
                if value_as_f64(&value).is_none() {
                    return Err(DslError::InvalidExpression {
                        position: operator_pos,
                        reason: format!(
                            "унарный '+' неприменим к значению типа {}",
                            value.type_name()
                        ),
                    });
                }
                Ok(value)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Value, DslError> {
        let token = self.peek().ok_or(DslError::UnexpectedEof {
            position: self.source_len,
            expected: "значение",
        })?;
        let position = token.position;
        match &token.token {
            Token::Number(text) => {
                let text = text.clone();
                self.index += 1;
                parse_number_literal(&text, position)
            }
            Token::String(text) => {
                let value = Value::Text(text.clone());
                self.index += 1;
                Ok(value)
            }
            Token::Ident(name) if name == "true" => {
                self.index += 1;
                Ok(Value::Bool(true))
            }
            Token::Ident(name) if name == "false" => {
                self.index += 1;
                Ok(Value::Bool(false))
            }
            Token::LeftParen => {
                self.enter_nesting(position)?;
                self.index += 1;
                let inner = self.parse_expression();
                self.nesting -= 1;
                let inner = inner?;
                self.expect(Token::RightParen, "')'")?;
                Ok(inner)
            }
            Token::LeftBrace => self.parse_aggregate(position),
            _ => Err(DslError::UnexpectedToken {
                position,
                expected: "число, строку, true/false, '(' или '{'",
                found: token_description(token),
            }),
        }
    }

    fn parse_aggregate(&mut self, open_position: DslPosition) -> Result<Value, DslError> {
        self.enter_nesting(open_position)?;
        self.index += 1; // consume '{'
        let mut items: Vec<Value> = Vec::new();
        loop {
            if matches!(
                self.peek().map(|token| &token.token),
                Some(Token::RightBrace)
            ) {
                self.index += 1;
                break;
            }
            if self.peek().is_none() {
                return Err(DslError::UnexpectedEof {
                    position: self.source_len,
                    expected: "'}'",
                });
            }
            items.push(self.parse_expression()?);
            let Some(token) = self.peek() else {
                return Err(DslError::UnexpectedEof {
                    position: self.source_len,
                    expected: "',' или '}'",
                });
            };
            match &token.token {
                Token::Comma => {
                    self.index += 1;
                    // Allow a single trailing comma before '}'.
                    if matches!(self.peek().map(|next| &next.token), Some(Token::RightBrace)) {
                        self.index += 1;
                        break;
                    }
                }
                Token::RightBrace => {
                    self.index += 1;
                    break;
                }
                _ => {
                    return Err(DslError::UnexpectedToken {
                        position: token.position,
                        expected: "',' или '}'",
                        found: token_description(token),
                    })
                }
            }
        }
        self.nesting -= 1;
        aggregate_to_value(&items, open_position)
    }

    fn enter_nesting(&mut self, position: DslPosition) -> Result<(), DslError> {
        if self.nesting >= MAX_DSL_DEPTH {
            return Err(DslError::NestingTooDeep {
                position,
                limit: MAX_DSL_DEPTH,
            });
        }
        self.nesting += 1;
        Ok(())
    }

    fn expect(&mut self, expected_token: Token, description: &'static str) -> Result<(), DslError> {
        let token = self.peek().ok_or(DslError::UnexpectedEof {
            position: self.source_len,
            expected: description,
        })?;
        if token.token == expected_token {
            self.index += 1;
            Ok(())
        } else {
            Err(DslError::UnexpectedToken {
                position: token.position,
                expected: description,
                found: token_description(token),
            })
        }
    }

    fn expect_ident(
        &mut self,
        description: &'static str,
    ) -> Result<(String, DslPosition), DslError> {
        let token = self.peek().ok_or(DslError::UnexpectedEof {
            position: self.source_len,
            expected: description,
        })?;
        match &token.token {
            Token::Ident(value) => {
                let result = value.clone();
                let position = token.position;
                self.index += 1;
                Ok((result, position))
            }
            _ => Err(DslError::UnexpectedToken {
                position: token.position,
                expected: description,
                found: token_description(token),
            }),
        }
    }

    fn expect_usize(
        &mut self,
        description: &'static str,
    ) -> Result<(usize, DslPosition), DslError> {
        let token = self.peek().ok_or(DslError::UnexpectedEof {
            position: self.source_len,
            expected: description,
        })?;
        match &token.token {
            Token::Number(text) => {
                let value = text.parse::<usize>().map_err(|_| DslError::InvalidNumber {
                    position: token.position,
                })?;
                let position = token.position;
                self.index += 1;
                Ok((value, position))
            }
            _ => Err(DslError::UnexpectedToken {
                position: token.position,
                expected: description,
                found: token_description(token),
            }),
        }
    }

    fn peek(&self) -> Option<&LexedToken> {
        self.tokens.get(self.index)
    }
}

fn is_float_literal(text: &str) -> bool {
    text.contains('.') || text.contains('e') || text.contains('E')
}

fn parse_number_literal(text: &str, position: DslPosition) -> Result<Value, DslError> {
    if is_float_literal(text) {
        let number = text
            .parse::<f64>()
            .map_err(|_| DslError::InvalidNumber { position })?;
        if !number.is_finite() {
            return Err(DslError::NonFiniteValue { position });
        }
        Ok(Value::Number(number))
    } else {
        let integer = text
            .parse::<i64>()
            .map_err(|_| DslError::InvalidNumber { position })?;
        Ok(Value::Integer(integer))
    }
}

fn value_as_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Integer(integer) => Some(*integer as f64),
        Value::Number(number) => Some(*number),
        _ => None,
    }
}

fn negate_value(value: Value, position: DslPosition) -> Result<Value, DslError> {
    match value {
        Value::Integer(integer) => {
            integer
                .checked_neg()
                .map(Value::Integer)
                .ok_or_else(|| DslError::InvalidExpression {
                    position,
                    reason: "переполнение при смене знака целого числа".to_owned(),
                })
        }
        Value::Number(number) => {
            let negated = -number;
            if negated.is_finite() {
                Ok(Value::Number(negated))
            } else {
                Err(DslError::NonFiniteValue { position })
            }
        }
        other => Err(DslError::InvalidExpression {
            position,
            reason: format!(
                "унарный '-' неприменим к значению типа {}",
                other.type_name()
            ),
        }),
    }
}

fn apply_binary(
    operator: char,
    left: Value,
    right: Value,
    position: DslPosition,
) -> Result<Value, DslError> {
    if let (Value::Text(a), Value::Text(b)) = (&left, &right) {
        if operator == '+' {
            return Ok(Value::Text(format!("{a}{b}")));
        }
        return Err(DslError::InvalidExpression {
            position,
            reason: format!("операция '{operator}' неприменима к текстовым значениям"),
        });
    }

    if let (Value::Integer(a), Value::Integer(b)) = (&left, &right) {
        let result = match operator {
            '+' => a.checked_add(*b),
            '-' => a.checked_sub(*b),
            '*' => a.checked_mul(*b),
            '/' => a.checked_div(*b),
            _ => None,
        };
        return result
            .map(Value::Integer)
            .ok_or_else(|| DslError::InvalidExpression {
                position,
                reason: format!(
                    "целочисленная операция '{operator}' переполнена или выполнено деление на ноль"
                ),
            });
    }

    let Some(x) = value_as_f64(&left) else {
        return Err(DslError::InvalidExpression {
            position,
            reason: format!(
                "операция '{operator}' неприменима к значению типа {}",
                left.type_name()
            ),
        });
    };
    let Some(y) = value_as_f64(&right) else {
        return Err(DslError::InvalidExpression {
            position,
            reason: format!(
                "операция '{operator}' неприменима к значению типа {}",
                right.type_name()
            ),
        });
    };
    let number = match operator {
        '+' => x + y,
        '-' => x - y,
        '*' => x * y,
        '/' => {
            if y == 0.0 {
                return Err(DslError::InvalidExpression {
                    position,
                    reason: "деление на ноль".to_owned(),
                });
            }
            x / y
        }
        _ => {
            return Err(DslError::InvalidExpression {
                position,
                reason: format!("неподдерживаемый оператор '{operator}'"),
            })
        }
    };
    if !number.is_finite() {
        return Err(DslError::NonFiniteValue { position });
    }
    Ok(Value::Number(number))
}

/// Convert an evaluated aggregate into the matching engine value.
///
/// Arity follows the core value model: 2 components -> vec2, 3 -> vec3,
/// 4 -> quaternion `[x, y, z, w]`, 16 -> column-major mat4.
fn aggregate_to_value(items: &[Value], position: DslPosition) -> Result<Value, DslError> {
    if items.is_empty() {
        return Err(DslError::InvalidExpression {
            position,
            reason: "агрегат не может быть пустым".to_owned(),
        });
    }
    let mut components: Vec<f64> = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::Integer(integer) => components.push(*integer as f64),
            Value::Number(number) => components.push(*number),
            other => {
                return Err(DslError::InvalidExpression {
                    position,
                    reason: format!(
                        "компоненты агрегата должны быть числами, получено {}",
                        other.type_name()
                    ),
                })
            }
        }
    }
    let value = match components.len() {
        2 => Value::Vector2([components[0] as f32, components[1] as f32]),
        3 => Value::Vector3([
            components[0] as f32,
            components[1] as f32,
            components[2] as f32,
        ]),
        4 => Value::Quaternion([
            components[0] as f32,
            components[1] as f32,
            components[2] as f32,
            components[3] as f32,
        ]),
        16 => {
            let mut matrix = [0.0f32; 16];
            for (slot, component) in matrix.iter_mut().zip(components.iter()) {
                *slot = *component as f32;
            }
            Value::Matrix4(matrix)
        }
        count => {
            return Err(DslError::InvalidExpression {
                position,
                reason: format!(
                    "агрегат поддерживает 2 (vec2), 3 (vec3), 4 (quaternion) или 16 (mat4) компонентов, получено {count}"
                ),
            })
        }
    };
    value
        .validate_finite()
        .map_err(|_| DslError::NonFiniteValue { position })?;
    Ok(value)
}

fn is_identifier_start(ch: char) -> bool {
    ch == '_' || ch.is_ascii_alphabetic()
}

fn is_identifier_continue(ch: char) -> bool {
    ch == '_' || ch.is_ascii_alphanumeric()
}

fn token_description(token: &LexedToken) -> String {
    match &token.token {
        Token::Ident(value) => format!("идентификатор '{value}'"),
        Token::Number(value) => format!("число '{value}'"),
        Token::String(_) => "строка".to_owned(),
        Token::Semicolon => "';'".to_owned(),
        Token::Dot => "'.'".to_owned(),
        Token::Equals => "'='".to_owned(),
        Token::Arrow => "'->'".to_owned(),
        Token::LeftParen => "'('".to_owned(),
        Token::RightParen => "')'".to_owned(),
        Token::Comma => "','".to_owned(),
        Token::LeftBrace => "'{'".to_owned(),
        Token::RightBrace => "'}'".to_owned(),
        Token::Plus => "'+'".to_owned(),
        Token::Minus => "'-'".to_owned(),
        Token::Star => "'*'".to_owned(),
        Token::Slash => "'/'".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::*;

    /// Find the byte offset of the `n`-th (zero based) occurrence of `needle`.
    fn nth_position(source: &str, needle: &str, n: usize) -> usize {
        match source.match_indices(needle).nth(n) {
            Some((index, _)) => index,
            None => panic!("ожидалось вхождение {needle} #{n}"),
        }
    }

    /// FNV-1a style byte fold used by the deterministic benchmark smoke test.
    fn fnv_mix(acc: &mut u64, bytes: &[u8]) {
        for byte in bytes {
            *acc ^= u64::from(*byte);
            *acc = acc.wrapping_mul(1_099_511_628_211);
        }
    }

    // ----- Original regression tests (strengthened: no vacuous early return)

    #[test]
    fn parse_rejects_unknown_command() {
        let result = parse("foo;");
        assert!(result.is_err());
    }

    #[test]
    fn parse_rejects_unterminated_string() {
        let result = parse("create a \"unterminated;");
        assert!(result.is_err());
    }

    #[test]
    fn non_finite_number_is_rejected() {
        let result = parse("set a.value = NaN;");
        assert!(result.is_err());
    }

    #[test]
    fn source_too_large_is_rejected() {
        let source = "a".repeat(MAX_DSL_SOURCE_BYTES + 1);
        let result = parse(&source);
        assert!(matches!(result, Err(DslError::SourceTooLarge { .. })));
    }

    #[test]
    fn run_constant_and_output() {
        let source = "create a ConstantInt; set a.value = 42; run; output a.0;";
        let result = run(source).expect("constant program must run");
        assert_eq!(result.outputs.get("a.0"), Some(&Value::Integer(42)));
    }

    #[test]
    fn run_addition_graph() {
        let source = "create a ConstantInt; create b ConstantInt; create c Add; set a.value = 2; set b.value = 3; connect a.0 -> c.0; connect b.0 -> c.1; run; output c.0;";
        let result = run(source).expect("addition graph must run");
        assert_eq!(result.outputs.get("c.0"), Some(&Value::Integer(5)));
    }

    #[test]
    fn invalid_port_is_rejected() {
        let source = "create a ConstantInt; run; output a.5;";
        let result = run(source);
        assert!(matches!(result, Err(DslError::InvalidPort { port: 5, .. })));
    }

    #[test]
    fn missing_run_is_rejected() {
        let source = "create a ConstantInt; output a.0;";
        let result = run(source);
        assert!(matches!(result, Err(DslError::MissingRun { .. })));
    }

    #[test]
    fn duplicate_alias_is_rejected() {
        let source = "create a ConstantInt; create a ConstantInt;";
        let program = parse(source).expect("duplicate aliases still parse");
        let mut factory = NodeFactory::new();
        factory.register_core().expect("core factory registers");
        let result = program.execute(&factory);
        assert!(matches!(result, Err(DslError::DuplicateAlias { .. })));
    }

    #[test]
    fn unknown_node_is_rejected() {
        let source = "create a MissingNode;";
        let result = run(source);
        assert!(matches!(result, Err(DslError::UnknownNode { .. })));
    }

    #[test]
    fn determinism() {
        let source = "create a ConstantInt; set a.value = 7; run; output a.0;";
        let first = run(source).expect("first run");
        let second = run(source).expect("second run");
        assert_eq!(first.outputs, second.outputs);
        let first_json = first.graph.to_json().expect("graph json");
        let second_json = second.graph.to_json().expect("graph json");
        assert_eq!(first_json, second_json);
    }

    // ----- Lexer/parser regressions found in the T-199 audit

    #[test]
    fn arrow_is_lexed_and_connect_works_without_spaces() {
        let spaced = "create a ConstantInt; create b ConstantInt; create c Add; set a.value = 2; set b.value = 3; connect a.0 -> c.0; connect b.0 -> c.1; run; output c.0;";
        let compact = spaced.replace(" -> ", "->");
        let result = run(&compact).expect("compact arrow syntax must run");
        assert_eq!(result.outputs.get("c.0"), Some(&Value::Integer(5)));

        let parsed = parse("connect a.0->b.1;").expect("compact arrow parses");
        assert_eq!(parsed.statements.len(), 1);
    }

    #[test]
    fn multibyte_characters_are_reported_not_panicked() {
        for source in ["€", "中", "😀", "я", "create a 中;"] {
            let result = parse(source);
            assert!(
                matches!(result, Err(DslError::UnexpectedCharacter { .. })),
                "source {source:?} must be a typed error, got {result:?}"
            );
        }
    }

    #[test]
    fn source_size_boundary_accepts_exact_limit() {
        let base = "run;";
        let mut exact = base.to_owned();
        exact.push_str(&" ".repeat(MAX_DSL_SOURCE_BYTES - base.len()));
        assert_eq!(exact.len(), MAX_DSL_SOURCE_BYTES);
        assert!(parse(&exact).is_ok());

        let too_large = format!("{exact} ");
        assert_eq!(too_large.len(), MAX_DSL_SOURCE_BYTES + 1);
        assert!(matches!(
            parse(&too_large),
            Err(DslError::SourceTooLarge { .. })
        ));
    }

    #[test]
    fn token_limit_is_enforced_during_lexing() {
        let tokens = MAX_DSL_TOKENS + 1;
        let source = vec!["a"; tokens].join(" ");
        assert!(source.len() <= MAX_DSL_SOURCE_BYTES);
        let result = parse(&source);
        assert!(matches!(
            result,
            Err(DslError::TooManyTokens { count, limit })
                if count == MAX_DSL_TOKENS + 1 && limit == MAX_DSL_TOKENS
        ));

        let boundary = vec!["a"; MAX_DSL_TOKENS].join(" ");
        let boundary_result = parse(&boundary);
        assert!(
            !matches!(boundary_result, Err(DslError::TooManyTokens { .. })),
            "exact token budget must not be a token-limit error"
        );
    }

    #[test]
    fn statement_limit_boundary() {
        let ok = "run;".repeat(MAX_DSL_STATEMENTS);
        let program = parse(&ok).expect("exact statement budget parses");
        assert_eq!(program.statements.len(), MAX_DSL_STATEMENTS);

        let too_many = "run;".repeat(MAX_DSL_STATEMENTS + 1);
        assert!(matches!(
            parse(&too_many),
            Err(DslError::TooManyStatements { count, .. })
                if count == MAX_DSL_STATEMENTS + 1
        ));
    }

    #[test]
    fn alias_limit_is_enforced_at_execution() {
        let mut source = String::new();
        for index in 0..MAX_DSL_ALIASES {
            write!(source, "create n{index} ConstantInt; ")
                .expect("запись в строку не может завершиться ошибкой");
        }
        let program = parse(&source).expect("alias budget parses");
        let mut factory = NodeFactory::new();
        factory.register_core().expect("register core");
        let result = program.execute(&factory);
        assert!(result.is_ok(), "exact alias budget executes: {result:?}");

        source.push_str("create overflow ConstantInt;");
        let program = parse(&source).expect("one extra create still parses");
        let result = program.execute(&factory);
        assert!(matches!(
            result,
            Err(DslError::TooManyAliases { count, limit, .. })
                if count == MAX_DSL_ALIASES + 1 && limit == MAX_DSL_ALIASES
        ));
    }

    #[test]
    fn identifier_length_boundary() {
        let ok = format!("create a {};", "x".repeat(MAX_DSL_IDENTIFIER_CHARS));
        assert!(parse(&ok).is_ok());

        let too_long = format!("create a {};", "x".repeat(MAX_DSL_IDENTIFIER_CHARS + 1));
        assert!(matches!(
            parse(&too_long),
            Err(DslError::IdentifierTooLong { .. })
        ));
    }

    #[test]
    fn string_length_boundary() {
        let ok = format!("set a.v = \"{}\";", "y".repeat(MAX_DSL_STRING_BYTES));
        assert!(parse(&ok).is_ok());

        let too_long = format!("set a.v = \"{}\";", "y".repeat(MAX_DSL_STRING_BYTES + 1));
        assert!(matches!(
            parse(&too_long),
            Err(DslError::StringTooLarge { .. })
        ));
    }

    #[test]
    fn string_escapes_are_validated() {
        let parsed = parse("set a.v = \"a\\n\\t\\r\\\\\\\"b\";").expect("escapes parse");
        match &parsed.statements[0] {
            Statement::Set {
                value: Value::Text(text),
                ..
            } => {
                assert_eq!(text, "a\n\t\r\\\"b");
            }
            other => panic!("expected text set, got {other:?}"),
        }

        let bad = parse("set a.v = \"\\q\";");
        assert!(matches!(
            bad,
            Err(DslError::InvalidEscape { character: 'q', .. })
        ));

        let eof_escape = parse("set a.v = \"abc\\");
        assert!(matches!(
            eof_escape,
            Err(DslError::UnterminatedString { .. })
        ));
    }

    #[test]
    fn numeric_literal_forms_and_overflows() {
        let value_of = |source: &str| -> Value {
            let program = parse(&format!("set a.v = {source};")).expect("literal parses");
            match &program.statements[0] {
                Statement::Set { value, .. } => value.clone(),
                other => panic!("expected set, got {other:?}"),
            }
        };
        assert_eq!(value_of("42"), Value::Integer(42));
        assert_eq!(value_of("-42"), Value::Integer(-42));
        assert_eq!(value_of("+7"), Value::Integer(7));
        assert_eq!(value_of("-9223372036854775808"), Value::Integer(i64::MIN));
        assert_eq!(value_of("1.5"), Value::Number(1.5));
        assert_eq!(value_of("1."), Value::Number(1.0));
        assert_eq!(value_of("1e3"), Value::Number(1000.0));
        assert_eq!(value_of("1.5e-2"), Value::Number(0.015));

        assert!(matches!(
            parse("set a.v = 99999999999999999999;"),
            Err(DslError::InvalidNumber { .. })
        ));
        assert!(matches!(
            parse("set a.v = 1e999;"),
            Err(DslError::NonFiniteValue { .. })
        ));
        assert!(parse("set a.v = 1e;").is_err());
        assert!(parse("set a.v = 1.2.3;").is_err());
    }

    #[test]
    fn constant_expressions_fold_with_precedence() {
        let value_of = |expr: &str| -> Value {
            let program = parse(&format!("set a.v = {expr};")).expect("expression parses");
            match &program.statements[0] {
                Statement::Set { value, .. } => value.clone(),
                other => panic!("expected set, got {other:?}"),
            }
        };
        assert_eq!(value_of("2 + 3 * 4"), Value::Integer(14));
        assert_eq!(value_of("(2 + 3) * 4"), Value::Integer(20));
        assert_eq!(value_of("7 / 2"), Value::Integer(3));
        assert_eq!(value_of("7.0 / 2"), Value::Number(3.5));
        assert_eq!(value_of("2 * 3 + 4"), Value::Integer(10));
        assert_eq!(value_of("-5 + 2"), Value::Integer(-3));
        assert_eq!(value_of("-(2 + 3)"), Value::Integer(-5));
        assert_eq!(
            value_of("\"foo\" + \"bar\""),
            Value::Text("foobar".to_owned())
        );

        assert!(matches!(
            parse("set a.v = 1 / 0;"),
            Err(DslError::InvalidExpression { .. })
        ));
        assert!(matches!(
            parse("set a.v = 9223372036854775807 + 1;"),
            Err(DslError::InvalidExpression { .. })
        ));
        assert!(matches!(
            parse("set a.v = \"a\" - \"b\";"),
            Err(DslError::InvalidExpression { .. })
        ));
    }

    #[test]
    fn expression_depth_limit_is_enforced() {
        let deep = format!(
            "set a.v = {}{}{};",
            "(".repeat(MAX_DSL_DEPTH),
            "1",
            ")".repeat(MAX_DSL_DEPTH)
        );
        assert!(parse(&deep).is_ok(), "depth exactly at limit is accepted");

        let too_deep = format!(
            "set a.v = {}{}{};",
            "(".repeat(MAX_DSL_DEPTH + 1),
            "1",
            ")".repeat(MAX_DSL_DEPTH + 1)
        );
        assert!(matches!(
            parse(&too_deep),
            Err(DslError::NestingTooDeep {
                limit: MAX_DSL_DEPTH,
                ..
            })
        ));
    }

    #[test]
    fn aggregate_literals_follow_arity() {
        let value_of = |expr: &str| -> Value {
            let program = parse(&format!("set a.v = {expr};")).expect("aggregate parses");
            match &program.statements[0] {
                Statement::Set { value, .. } => value.clone(),
                other => panic!("expected set, got {other:?}"),
            }
        };
        assert_eq!(value_of("{1, 2}"), Value::Vector2([1.0, 2.0]));
        assert_eq!(value_of("{1.0, 2.0, 3.0}"), Value::Vector3([1.0, 2.0, 3.0]));
        assert_eq!(
            value_of("{0.0, 0.0, 0.0, 1.0}"),
            Value::Quaternion([0.0, 0.0, 0.0, 1.0])
        );
        let matrix = value_of("{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}");
        assert!(matches!(matrix, Value::Matrix4(_)));

        assert!(matches!(
            parse("set a.v = {};"),
            Err(DslError::InvalidExpression { .. })
        ));
        assert!(matches!(
            parse("set a.v = {1};"),
            Err(DslError::InvalidExpression { .. })
        ));
        assert!(matches!(
            parse("set a.v = {1,2,3,4,5};"),
            Err(DslError::InvalidExpression { .. })
        ));
        assert!(parse("set a.v = {1, 2, 3,};").is_ok());
    }

    #[test]
    fn vec3_constant_runs_end_to_end() {
        let source = "create v ConstantVec3; set v.value = {1.0, 2.0, 3.0}; run; output v.0;";
        let result = run(source).expect("vec3 program runs");
        assert_eq!(
            result.outputs.get("v.0"),
            Some(&Value::Vector3([1.0, 2.0, 3.0]))
        );
    }

    #[test]
    fn float_and_text_constants_run() {
        let source = "create f ConstantFloat; set f.value = 1.5; create t ConstantText; set t.value = \"привет\"; run; output f.0; output t.0;";
        let result = run(source).expect("float/text program runs");
        assert_eq!(result.outputs.get("f.0"), Some(&Value::Number(1.5)));
        assert_eq!(
            result.outputs.get("t.0"),
            Some(&Value::Text("привет".to_owned()))
        );
    }

    #[test]
    fn execution_errors_carry_exact_positions() {
        let unknown_alias = "create a ConstantInt;\nset missing.value = 1;\nrun;\n";
        let position = unknown_alias.find("missing").expect("marker");
        let error = run(unknown_alias).expect_err("unknown alias errors");
        assert!(matches!(
            error,
            DslError::UnknownAlias {
                position: p,
                ..
            } if p == position
        ));

        let unknown_node = "create a MissingNode;";
        let position = unknown_node.find("MissingNode").expect("marker");
        let error = run(unknown_node).expect_err("unknown node errors");
        assert!(matches!(
            error,
            DslError::UnknownNode {
                position: p,
                ..
            } if p == position
        ));

        let duplicate = "create a ConstantInt; create a ConstantInt;";
        let position = nth_position(duplicate, "a ConstantInt", 1);
        // The public parse/execute pair keeps the historical position-less
        // AST; precise positions are carried by the end-to-end `run` path.
        let error = run(duplicate).expect_err("duplicate errors");
        assert!(matches!(
            error,
            DslError::DuplicateAlias {
                position: p,
                ..
            } if p == position
        ));

        let bad_port = "create a ConstantInt; run; output a.9;";
        let position = bad_port.find('9').expect("marker");
        let error = run(bad_port).expect_err("bad port errors");
        assert!(matches!(
            error,
            DslError::InvalidPort {
                position: p,
                port: 9,
                ..
            } if p == position
        ));

        let missing_run = "create a ConstantInt; output a.0;";
        let position = missing_run.find("output").expect("marker");
        let error = run(missing_run).expect_err("missing run errors");
        assert!(matches!(
            error,
            DslError::MissingRun {
                position: p
            } if p == position
        ));

        let mismatch = "create a ConstantInt; create g Gain; connect a.0 -> g.0;";
        let position = mismatch.find("connect").expect("marker");
        let error = run(mismatch).expect_err("type mismatch errors");
        assert!(matches!(
            error,
            DslError::PortTypeMismatch {
                position: p,
                ..
            } if p == position
        ));
    }

    #[test]
    fn stale_results_are_rejected_until_rerun() {
        let stale = "create a ConstantInt; set a.value = 1; run; set a.value = 2; output a.0;";
        let position = stale.find("output").expect("marker");
        let error = run(stale).expect_err("stale output errors");
        assert!(matches!(
            error,
            DslError::StaleResults {
                position: p
            } if p == position
        ));

        let rerun = "create a ConstantInt; set a.value = 1; run; set a.value = 2; run; output a.0;";
        let result = run(rerun).expect("rerun refreshes results");
        assert_eq!(result.outputs.get("a.0"), Some(&Value::Integer(2)));
    }

    #[test]
    fn graph_backstop_errors_are_typed() {
        // Same input port connected twice: graph rejects the second edge.
        let double_input = "create a ConstantInt; create b ConstantInt; create c Add; connect a.0 -> c.0; connect b.0 -> c.0;";
        assert!(matches!(run(double_input), Err(DslError::Graph(_))));

        // Self connection is a cycle.
        let cycle = "create c Add; connect c.0 -> c.0;";
        assert!(matches!(run(cycle), Err(DslError::Graph(_))));
    }

    #[test]
    fn empty_and_whitespace_programs_run() {
        let empty = run("").expect("empty program runs");
        assert!(empty.outputs.is_empty());
        let whitespace = run("   \n\t").expect("whitespace program runs");
        assert!(whitespace.outputs.is_empty());
        // A lone semicolon is not a valid command.
        assert!(run(";").is_err());
    }

    #[test]
    fn public_dsl_wrapper_matches_free_functions() {
        let via_wrapper = Dsl::run("create a ConstantInt; set a.value = 11; run; output a.0;")
            .expect("wrapper run");
        let via_free =
            run("create a ConstantInt; set a.value = 11; run; output a.0;").expect("free run");
        assert_eq!(via_wrapper.outputs, via_free.outputs);
        assert!(Dsl::parse("run;").is_ok());
    }

    #[test]
    fn benchmark_smoke_dsl_graph_checksum() {
        // Deterministic fixed-size workload (no wall-clock timing): a chain of
        // additions fed by constant nodes, parsed and executed twice.
        const N: usize = 64;
        let mut source = String::new();
        source.push_str("create a ConstantInt; set a.value = 1; ");
        let mut previous = "a".to_owned();
        for index in 0..N {
            let constant = format!("c{index}");
            let sum = format!("s{index}");
            write!(source, "create {constant} ConstantInt; ")
                .expect("запись в строку не может завершиться ошибкой");
            write!(source, "set {constant}.value = 1; ")
                .expect("запись в строку не может завершиться ошибкой");
            write!(source, "create {sum} Add; ")
                .expect("запись в строку не может завершиться ошибкой");
            write!(source, "connect {previous}.0 -> {sum}.0; ")
                .expect("запись в строку не может завершиться ошибкой");
            write!(source, "connect {constant}.0 -> {sum}.1; ")
                .expect("запись в строку не может завершиться ошибкой");
            previous = sum;
        }
        write!(source, "run; output {previous}.0;")
            .expect("запись в строку не может завершиться ошибкой");

        let program = parse(&source).expect("benchmark source parses");
        assert!(program.statements.len() <= MAX_DSL_STATEMENTS);
        assert!(program.statements.len() < 400);

        let first = run(&source).expect("benchmark graph runs");
        let second = run(&source).expect("benchmark graph reruns");

        assert_eq!(
            first.outputs.get(&format!("{previous}.0")),
            Some(&Value::Integer(N as i64 + 1))
        );
        assert_eq!(first.outputs, second.outputs);
        assert_eq!(first.graph.nodes().count(), 1 + 2 * N);
        assert_eq!(first.graph.connections().count(), 2 * N);

        let first_json = first.graph.to_json().expect("deterministic graph json");
        let second_json = second.graph.to_json().expect("deterministic graph json");
        assert_eq!(first_json, second_json);

        let reparsed = parse(&source).expect("reparse");
        assert_eq!(program, reparsed);

        // FNV-1a style fold over the stable serialized graph and its shape.
        let fold_run = |json: &str,
                        node_count: usize,
                        connection_count: usize,
                        outputs: &BTreeMap<String, Value>|
         -> u64 {
            let mut checksum = 14_695_981_039_346_656_037u64;
            fnv_mix(&mut checksum, json.as_bytes());
            fnv_mix(&mut checksum, &(node_count as u64).to_le_bytes());
            fnv_mix(&mut checksum, &(connection_count as u64).to_le_bytes());
            for (key, value) in outputs {
                fnv_mix(&mut checksum, key.as_bytes());
                if let Value::Integer(number) = value {
                    fnv_mix(&mut checksum, &number.to_le_bytes());
                }
            }
            checksum
        };
        let first_checksum = fold_run(
            &first_json,
            first.graph.nodes().count(),
            first.graph.connections().count(),
            &first.outputs,
        );
        let second_checksum = fold_run(
            &second_json,
            second.graph.nodes().count(),
            second.graph.connections().count(),
            &second.outputs,
        );
        assert_ne!(first_checksum, 0);
        assert_eq!(first_checksum, second_checksum);
    }

    #[test]
    fn every_error_variant_has_non_empty_russian_message() {
        let errors: Vec<DslError> = vec![
            DslError::SourceTooLarge { size: 1, limit: 0 },
            DslError::TooManyTokens { count: 1, limit: 0 },
            DslError::TooManyStatements { count: 1, limit: 0 },
            DslError::UnexpectedCharacter {
                position: 3,
                character: 'я',
            },
            DslError::UnterminatedString { position: 3 },
            DslError::UnexpectedToken {
                position: 3,
                expected: "ожидаемое",
                found: "найденное".to_owned(),
            },
            DslError::UnexpectedEof {
                position: 3,
                expected: "ожидаемое",
            },
            DslError::InvalidNumber { position: 3 },
            DslError::InvalidIdentifier { position: 3 },
            DslError::StringTooLarge {
                position: 3,
                size: 9,
                limit: 8,
            },
            DslError::IdentifierTooLong {
                position: 3,
                size: 9,
                limit: 8,
            },
            DslError::DuplicateAlias {
                position: 3,
                alias: "a".to_owned(),
            },
            DslError::UnknownAlias {
                position: 3,
                alias: "a".to_owned(),
            },
            DslError::UnknownNode {
                position: 3,
                name: "Node".to_owned(),
            },
            DslError::InvalidPort {
                position: 3,
                node: "a".to_owned(),
                port: 2,
                available: 1,
            },
            DslError::MissingRun { position: 3 },
            DslError::NoResult {
                position: 3,
                node: "a".to_owned(),
                port: 0,
            },
            DslError::NonFiniteValue { position: 3 },
            DslError::NestingTooDeep {
                position: 3,
                limit: 64,
            },
            DslError::InvalidExpression {
                position: 3,
                reason: "причина".to_owned(),
            },
            DslError::InvalidEscape {
                position: 3,
                character: 'q',
            },
            DslError::TooManyAliases {
                position: 3,
                count: 257,
                limit: 256,
            },
            DslError::StaleResults { position: 3 },
            DslError::PortTypeMismatch {
                position: 3,
                source_type: "integer".to_owned(),
                destination_type: "number".to_owned(),
            },
            DslError::Graph("граф".to_owned()),
            DslError::Execution("исполнение".to_owned()),
            DslError::Factory("фабрика".to_owned()),
        ];
        assert_eq!(errors.len(), 27);
        for error in &errors {
            let message = error.to_string();
            assert!(!message.trim().is_empty(), "пустое сообщение для {error:?}");
            assert!(
                !message.contains('{') && !message.contains('}'),
                "незаполненный шаблон в сообщении: {message}"
            );
            // Display must be deterministic.
            assert_eq!(message, error.to_string());
        }
    }

    #[test]
    fn large_source_above_old_limit_parses_and_runs_deterministically() {
        // Old limit was 64 KiB; the new limit is 1 MiB. Build a deterministic program
        // larger than 64 KiB that still executes correctly.
        let mut source = String::from(
            "create a ConstantInt; create b ConstantInt; create c Add; set a.value = 2; set b.value = 3; connect a.0 -> c.0; connect b.0 -> c.1; run; output c.0;",
        );
        // Pad with spaces (ignored by lexer, counted by source-size limit) to exceed the old 64 KiB limit.
        if source.len() <= 64 * 1024 {
            source.push_str(&" ".repeat(64 * 1024 - source.len() + 1));
        }
        assert!(source.len() > 64 * 1024);
        assert!(source.len() <= MAX_DSL_SOURCE_BYTES);

        let result1 = run(&source).expect("large source must run");
        let result2 = run(&source).expect("large source must run deterministically");
        assert_eq!(result1.outputs, result2.outputs);
        assert_eq!(result1.outputs.get("c.0"), Some(&Value::Integer(5)));
        let json1 = result1.graph.to_json().expect("graph json");
        let json2 = result2.graph.to_json().expect("graph json");
        assert_eq!(json1, json2);
    }

    #[test]
    fn dsl_parse_benchmark_smoke() {
        let source = "create a ConstantInt; create b ConstantInt; create c Add; set a.value = 2; set b.value = 3; connect a.0 -> c.0; connect b.0 -> c.1; run; output c.0;";
        let mut checksum: u64 = 0;
        for _ in 0..128 {
            let result = run(source).expect("smoke program must run");
            checksum = checksum
                .wrapping_mul(131)
                .wrapping_add(result.outputs.len() as u64);
            if let Some(Value::Integer(value)) = result.outputs.get("c.0") {
                checksum = checksum.wrapping_mul(131).wrapping_add(*value as u64);
            }
        }
        assert!(checksum > 0);
    }
}
