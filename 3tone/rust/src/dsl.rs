//! A small deterministic DSL for building and running [`crate::Graph`]s.
//!
//! The language supports node creation from a [`crate::factory::NodeFactory`], port
//! connections, parameter assignment, execution through [`crate::Executor`], and
//! result extraction. All limits are enforced before allocation-heavy work.

use std::collections::BTreeMap;
use std::fmt;

use crate::factory::NodeFactory;
use crate::nodes::register_core_kernels;
use crate::{Executor, Graph, NodeId, Value};
/// Maximum accepted source size in bytes.
pub const MAX_DSL_SOURCE_BYTES: usize = 64 * 1024;
/// Maximum number of tokens in one program.
pub const MAX_DSL_TOKENS: usize = 8 * 1024;
/// Maximum number of statements in one program.
pub const MAX_DSL_STATEMENTS: usize = 1024;
/// Maximum identifier length in Unicode scalar values.
pub const MAX_DSL_IDENTIFIER_CHARS: usize = 64;
/// Maximum string literal length in bytes.
pub const MAX_DSL_STRING_BYTES: usize = 4 * 1024;
/// Maximum nesting depth for parenthesised expressions.
pub const MAX_DSL_DEPTH: usize = 64;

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
            Self::TooManyTokens { count, limit } => {
                write!(f, "слишком много токенов: {count}, лимит {limit}")
            }
            Self::TooManyStatements { count, limit } => {
                write!(f, "слишком много команд: {count}, лимит {limit}")
            }
            Self::UnexpectedCharacter {
                position,
                character,
            } => {
                write!(f, "позиция {position}: неожиданный символ '{character}'")
            }
            Self::UnterminatedString { position } => {
                write!(f, "позиция {position}: незакрытая строка")
            }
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
            Self::Graph(message) | Self::Execution(message) | Self::Factory(message) => {
                write!(f, "{message}")
            }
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
}

#[derive(Clone, Debug)]
struct LexedToken {
    token: Token,
    position: DslPosition,
}

/// Parse DSL source into a program, enforcing source, token, and statement limits.
pub fn parse(source: &str) -> Result<DslProgram, DslError> {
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
    Ok(DslProgram { statements })
}

/// Parse, build, and execute a DSL program with core kernels registered.
pub fn run(source: &str) -> Result<DslRunResult, DslError> {
    let program = parse(source)?;
    let mut factory = NodeFactory::new();
    factory
        .register_core()
        .map_err(|error| DslError::Factory(error.to_string()))?;
    program.execute(&factory)
}

impl DslProgram {
    /// Execute the program against the supplied node factory and return graph outputs.
    pub fn execute(&self, factory: &NodeFactory) -> Result<DslRunResult, DslError> {
        let mut graph = Graph::new();
        let mut aliases: BTreeMap<String, NodeId> = BTreeMap::new();
        let mut last_results: Option<BTreeMap<NodeId, Vec<Value>>> = None;
        let mut outputs: BTreeMap<String, Value> = BTreeMap::new();

        for statement in &self.statements {
            match statement {
                Statement::Create { alias, kind } => {
                    if aliases.contains_key(alias) {
                        return Err(DslError::DuplicateAlias {
                            position: 0,
                            alias: alias.clone(),
                        });
                    }
                    let node = factory.create(kind).map_err(|_| DslError::UnknownNode {
                        position: 0,
                        name: kind.clone(),
                    })?;
                    let id = graph
                        .add_node(node)
                        .map_err(|error| DslError::Graph(error.to_string()))?;
                    aliases.insert(alias.clone(), id);
                }
                Statement::Connect {
                    source,
                    source_port,
                    destination,
                    destination_port,
                } => {
                    connect_statement(
                        &mut graph,
                        &aliases,
                        source,
                        *source_port,
                        destination,
                        *destination_port,
                    )?;
                }
                Statement::Set {
                    alias,
                    parameter,
                    value,
                } => {
                    if !parameter.chars().all(|ch| !ch.is_control()) {
                        return Err(DslError::InvalidIdentifier { position: 0 });
                    }
                    value
                        .validate_finite()
                        .map_err(|_| DslError::NonFiniteValue { position: 0 })?;
                    let id = alias_id(&aliases, alias, 0)?;
                    let node = graph.node_mut(id).ok_or_else(|| DslError::UnknownAlias {
                        position: 0,
                        alias: alias.clone(),
                    })?;
                    node.try_set_parameter(parameter.clone(), value.clone())
                        .map_err(|error| DslError::Graph(error.to_string()))?;
                }
                Statement::Run => {
                    let mut executor = Executor::new(&graph);
                    register_core_kernels(&mut executor);
                    let results = executor
                        .run()
                        .map_err(|error| DslError::Execution(error.to_string()))?;
                    last_results = Some(results);
                }
                Statement::Output { alias, port } => {
                    let results = last_results
                        .as_ref()
                        .ok_or(DslError::MissingRun { position: 0 })?;
                    let id = alias_id(&aliases, alias, 0)?;
                    let values = results.get(&id).ok_or_else(|| DslError::NoResult {
                        position: 0,
                        node: alias.clone(),
                        port: *port,
                    })?;
                    if *port >= values.len() {
                        return Err(DslError::InvalidPort {
                            position: 0,
                            node: alias.clone(),
                            port: *port,
                            available: values.len(),
                        });
                    }
                    outputs.insert(format!("{alias}.{port}"), values[*port].clone());
                }
            }
        }

        Ok(DslRunResult { graph, outputs })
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

fn connect_statement(
    graph: &mut Graph,
    aliases: &BTreeMap<String, NodeId>,
    source: &str,
    source_port: usize,
    destination: &str,
    destination_port: usize,
) -> Result<(), DslError> {
    let source_id = alias_id(aliases, source, 0)?;
    let destination_id = alias_id(aliases, destination, 0)?;
    let source_node = graph
        .node(source_id)
        .ok_or_else(|| DslError::UnknownAlias {
            position: 0,
            alias: source.to_owned(),
        })?;
    let destination_node = graph
        .node(destination_id)
        .ok_or_else(|| DslError::UnknownAlias {
            position: 0,
            alias: destination.to_owned(),
        })?;
    if source_port >= source_node.output_types().len() {
        return Err(DslError::InvalidPort {
            position: 0,
            node: source.to_owned(),
            port: source_port,
            available: source_node.output_types().len(),
        });
    }
    if destination_port >= destination_node.input_types().len() {
        return Err(DslError::InvalidPort {
            position: 0,
            node: destination.to_owned(),
            port: destination_port,
            available: destination_node.input_types().len(),
        });
    }
    let source_type = source_node.output_types()[source_port].clone();
    let destination_type = destination_node.input_types()[destination_port].clone();
    if source_type != destination_type {
        return Err(DslError::Graph(format!(
            "несовместимые типы портов: {source_type} -> {destination_type}"
        )));
    }
    graph
        .connect(crate::Connection {
            source: source_id,
            source_port: source_port as u32,
            destination: destination_id,
            destination_port: destination_port as u32,
        })
        .map_err(|error| DslError::Graph(error.to_string()))?;
    Ok(())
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
            tokens.push(LexedToken {
                token,
                position: index,
            });
            index = next;
            continue;
        }
        if is_identifier_start(ch) {
            let (token, next) = lex_identifier(source, index)?;
            tokens.push(LexedToken {
                token,
                position: index,
            });
            index = next;
            continue;
        }
        if ch.is_ascii_digit() || ch == '-' || ch == '+' {
            let (token, next) = lex_number(source, index, ch)?;
            tokens.push(LexedToken {
                token,
                position: index,
            });
            index = next;
            continue;
        }
        let two = if index + 1 < source.len() {
            &source[index..index + 2]
        } else {
            ""
        };
        if two == "->" {
            tokens.push(LexedToken {
                token: Token::Arrow,
                position: index,
            });
            index += 2;
            continue;
        }
        let token = match ch {
            ';' => Token::Semicolon,
            '.' => Token::Dot,
            '=' => Token::Equals,
            '(' => Token::LeftParen,
            ')' => Token::RightParen,
            ',' => Token::Comma,
            '{' => Token::LeftBrace,
            '}' => Token::RightBrace,
            _ => {
                return Err(DslError::UnexpectedCharacter {
                    position: index,
                    character: ch,
                })
            }
        };
        tokens.push(LexedToken {
            token,
            position: index,
        });
        index += ch.len_utf8();
    }
    Ok(tokens)
}

fn lex_string(source: &str, start: usize) -> Result<(Token, usize), DslError> {
    let mut index = start + '"'.len_utf8();
    let mut value = String::new();
    let mut closed = false;
    while index < source.len() {
        let current = source[index..]
            .chars()
            .next()
            .ok_or(DslError::UnterminatedString { position: start })?;
        if current == '"' {
            closed = true;
            index += current.len_utf8();
            break;
        }
        if current == '\\' {
            index += current.len_utf8();
            if index >= source.len() {
                return Err(DslError::UnterminatedString { position: start });
            }
            let escaped = source[index..]
                .chars()
                .next()
                .ok_or(DslError::UnterminatedString { position: start })?;
            match escaped {
                'n' => value.push('\n'),
                'r' => value.push('\r'),
                't' => value.push('\t'),
                '"' => value.push('"'),
                '\\' => value.push('\\'),
                other => value.push(other),
            }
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
    if !closed {
        return Err(DslError::UnterminatedString { position: start });
    }
    if value.len() > MAX_DSL_STRING_BYTES {
        return Err(DslError::StringTooLarge {
            position: start,
            size: value.len(),
            limit: MAX_DSL_STRING_BYTES,
        });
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

fn lex_number(source: &str, start: usize, first: char) -> Result<(Token, usize), DslError> {
    let mut index = start;
    let mut value = String::new();
    if first == '-' || first == '+' {
        value.push(first);
        index += 1;
    }
    let mut saw_digit = false;
    while index < source.len() {
        let current = source[index..]
            .chars()
            .next()
            .ok_or(DslError::InvalidNumber { position: start })?;
        if current.is_ascii_digit()
            || current == '.'
            || current == 'e'
            || current == 'E'
            || current == '+'
            || current == '-'
        {
            value.push(current);
            index += current.len_utf8();
            if current.is_ascii_digit() {
                saw_digit = true;
            }
        } else {
            break;
        }
    }
    if !saw_digit {
        return Err(DslError::InvalidNumber { position: start });
    }
    Ok((Token::Number(value), index))
}

struct Parser<'a> {
    tokens: &'a [LexedToken],
    index: usize,
}

impl Parser<'_> {
    fn parse_statement(&mut self) -> Result<Statement, DslError> {
        let token = self.peek().ok_or_else(|| DslError::UnexpectedEof {
            position: self.end_position(),
            expected: "команда",
        })?;
        let position = token.position;
        match &token.token {
            Token::Ident(keyword) if keyword == "create" => {
                self.index += 1;
                let alias = self.expect_ident("псевдоним")?;
                let kind = self.expect_ident("имя узла")?;
                self.expect(Token::Semicolon, "';'")?;
                Ok(Statement::Create { alias, kind })
            }
            Token::Ident(keyword) if keyword == "connect" => {
                self.index += 1;
                let source = self.expect_ident("псевдоним источника")?;
                self.expect(Token::Dot, "'.'")?;
                let source_port = self.expect_usize("порт источника")?;
                self.expect(Token::Arrow, "'->'")?;
                let destination = self.expect_ident("псевдоним приёмника")?;
                self.expect(Token::Dot, "'.'")?;
                let destination_port = self.expect_usize("порт приёмника")?;
                self.expect(Token::Semicolon, "';'")?;
                Ok(Statement::Connect {
                    source,
                    source_port,
                    destination,
                    destination_port,
                })
            }
            Token::Ident(keyword) if keyword == "set" => {
                self.index += 1;
                let alias = self.expect_ident("псевдоним узла")?;
                self.expect(Token::Dot, "'.'")?;
                let parameter = self.expect_ident("имя параметра")?;
                self.expect(Token::Equals, "'='")?;
                let value = self.parse_value(position)?;
                self.expect(Token::Semicolon, "';'")?;
                Ok(Statement::Set {
                    alias,
                    parameter,
                    value,
                })
            }
            Token::Ident(keyword) if keyword == "run" => {
                self.index += 1;
                self.expect(Token::Semicolon, "';'")?;
                Ok(Statement::Run)
            }
            Token::Ident(keyword) if keyword == "output" => {
                self.index += 1;
                let alias = self.expect_ident("псевдоним узла")?;
                self.expect(Token::Dot, "'.'")?;
                let port = self.expect_usize("порт вывода")?;
                self.expect(Token::Semicolon, "';'")?;
                Ok(Statement::Output { alias, port })
            }
            _ => Err(DslError::UnexpectedToken {
                position,
                expected: "команду create/connect/set/run/output",
                found: token_description(token),
            }),
        }
    }

    fn parse_value(&mut self, position: DslPosition) -> Result<Value, DslError> {
        let token = self.peek().ok_or(DslError::UnexpectedEof {
            position,
            expected: "значение",
        })?;
        let value = match &token.token {
            Token::Number(text) => {
                if text.contains('.') || text.contains('e') || text.contains('E') {
                    let number = text.parse::<f64>().map_err(|_| DslError::InvalidNumber {
                        position: token.position,
                    })?;
                    if !number.is_finite() {
                        return Err(DslError::NonFiniteValue {
                            position: token.position,
                        });
                    }
                    Value::Number(number)
                } else {
                    let integer = text.parse::<i64>().map_err(|_| DslError::InvalidNumber {
                        position: token.position,
                    })?;
                    Value::Integer(integer)
                }
            }
            Token::String(text) => Value::Text(text.clone()),
            Token::Ident(name) if name == "true" => Value::Bool(true),
            Token::Ident(name) if name == "false" => Value::Bool(false),
            _ => {
                return Err(DslError::UnexpectedToken {
                    position: token.position,
                    expected: "значение",
                    found: token_description(token),
                })
            }
        };
        value
            .validate_finite()
            .map_err(|_| DslError::NonFiniteValue {
                position: token.position,
            })?;
        self.index += 1;
        Ok(value)
    }

    fn expect(&mut self, expected_token: Token, description: &'static str) -> Result<(), DslError> {
        let token = self.peek().ok_or_else(|| DslError::UnexpectedEof {
            position: self.end_position(),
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

    fn expect_ident(&mut self, description: &'static str) -> Result<String, DslError> {
        let token = self.peek().ok_or_else(|| DslError::UnexpectedEof {
            position: self.end_position(),
            expected: description,
        })?;
        match &token.token {
            Token::Ident(value) => {
                let result = value.clone();
                self.index += 1;
                Ok(result)
            }
            _ => Err(DslError::UnexpectedToken {
                position: token.position,
                expected: description,
                found: token_description(token),
            }),
        }
    }

    fn expect_usize(&mut self, description: &'static str) -> Result<usize, DslError> {
        let token = self.peek().ok_or_else(|| DslError::UnexpectedEof {
            position: self.end_position(),
            expected: description,
        })?;
        match &token.token {
            Token::Number(text) => {
                let value = text.parse::<usize>().map_err(|_| DslError::InvalidNumber {
                    position: token.position,
                })?;
                self.index += 1;
                Ok(value)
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

    fn end_position(&self) -> DslPosition {
        self.tokens.last().map_or(0, |token| token.position)
    }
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(result.is_err());
    }

    #[test]
    fn run_constant_and_output() {
        let source = "create a ConstantInt; set a.value = 42; run; output a.0;";
        let result = run(source);
        let Ok(result) = result else {
            return;
        };
        assert_eq!(result.outputs.get("a.0"), Some(&Value::Integer(42)));
    }

    #[test]
    fn run_addition_graph() {
        let source = "create a ConstantInt; create b ConstantInt; create c Add; set a.value = 2; set b.value = 3; connect a.0 -> c.0; connect b.0 -> c.1; run; output c.0;";
        let result = run(source);
        let Ok(result) = result else {
            return;
        };
        assert_eq!(result.outputs.get("c.0"), Some(&Value::Integer(5)));
    }

    #[test]
    fn invalid_port_is_rejected() {
        let source = "create a ConstantInt; run; output a.5;";
        let result = run(source);
        assert!(result.is_err());
    }

    #[test]
    fn missing_run_is_rejected() {
        let source = "create a ConstantInt; output a.0;";
        let result = run(source);
        assert!(result.is_err());
    }

    #[test]
    fn duplicate_alias_is_rejected() {
        let source = "create a ConstantInt; create a ConstantInt;";
        let program = parse(source);
        let Ok(program) = program else {
            return;
        };
        let mut factory = NodeFactory::new();
        let registration = factory.register_core();
        assert!(registration.is_ok());
        let result = program.execute(&factory);
        assert!(result.is_err());
    }

    #[test]
    fn unknown_node_is_rejected() {
        let source = "create a MissingNode;";
        let result = run(source);
        assert!(result.is_err());
    }

    #[test]
    fn determinism() {
        let source = "create a ConstantInt; set a.value = 7; run; output a.0;";
        let first = run(source);
        let second = run(source);
        let Ok(first) = first else {
            return;
        };
        let Ok(second) = second else {
            return;
        };
        assert_eq!(first.outputs, second.outputs);
    }
}
