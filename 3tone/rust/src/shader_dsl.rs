use std::fmt;

/// Maximum source size accepted by the shader DSL (256 KiB).
pub const MAX_DSL_SOURCE_BYTES: usize = 256 * 1024;
/// Maximum number of tokens accepted by the lexer.
pub const MAX_DSL_TOKENS: usize = 16_384;
/// Maximum parse nesting depth (blocks/parens/struct/function bodies).
pub const MAX_DSL_NESTING: usize = 64;
/// Maximum number of declarations/statements in one list.
pub const MAX_DSL_ITEMS: usize = 1024;

/// Supported GLSL output targets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShaderTarget {
    /// GLSL 1.20 (Desktop GL 2.1).
    Glsl120,
    /// GLSL 3.30 core.
    Glsl330,
}

impl ShaderTarget {
    #[must_use]
    /// Return the GLSL preprocessor version directive for this target.
    pub const fn version_directive(self) -> &'static str {
        match self {
            Self::Glsl120 => "#version 120",
            Self::Glsl330 => "#version 330 core",
        }
    }
}

/// Source position (1-based line/column, byte offset).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Span {
    /// 1-based line.
    pub line: usize,
    /// 1-based column.
    pub column: usize,
    /// Byte offset from source start.
    pub offset: usize,
}

impl Span {
    #[must_use]
    /// Create a source span from 1-based line and column and a byte offset.
    pub const fn new(line: usize, column: usize, offset: usize) -> Self {
        Self {
            line,
            column,
            offset,
        }
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}

/// Typed shader DSL diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub enum ShaderDslError {
    /// Source is empty or whitespace only.
    EmptySource,
    /// Source exceeds limit.
    SourceTooLarge {
        /// Maximum accepted source size in bytes.
        limit: usize,
        /// Actual source size in bytes.
        actual: usize,
    },
    /// Invalid/unsupported byte.
    InvalidCharacter {
        /// Position of the invalid byte.
        span: Span,
        /// Invalid byte value.
        byte: u8,
    },
    /// Unterminated block comment.
    UnterminatedComment {
        /// Start position of the comment.
        span: Span,
    },
    /// Unterminated string literal.
    UnterminatedString {
        /// Start position of the string literal.
        span: Span,
    },
    /// Token limit exceeded.
    TooManyTokens {
        /// Maximum token count.
        limit: usize,
        /// Actual or requested token count.
        actual: usize,
    },
    /// Nesting limit exceeded.
    NestingTooDeep {
        /// Position where nesting exceeded the limit.
        span: Span,
        /// Maximum nesting depth.
        limit: usize,
    },
    /// Unexpected token.
    UnexpectedToken {
        /// Position of the unexpected token.
        span: Span,
        /// Token text that was found.
        found: String,
        /// Token or construct that was expected.
        expected: String,
    },
    /// Unexpected end of input.
    UnexpectedEof {
        /// Token or construct that was expected.
        expected: String,
    },
    /// Unknown GLSL/type name.
    UnknownType {
        /// Source span of the type name.
        span: Span,
        /// Unrecognized type name.
        name: String,
    },
    /// Unknown identifier in expression.
    UnknownIdentifier {
        /// Source span of the identifier.
        span: Span,
        /// Unrecognized identifier name.
        name: String,
    },
    /// Duplicate declaration.
    DuplicateDeclaration {
        /// Source span of the duplicate declaration.
        span: Span,
        /// Duplicated identifier name.
        name: String,
    },
    /// Invalid numeric literal (NaN/inf/out of range).
    InvalidNumber {
        /// Source span of the literal.
        span: Span,
        /// Literal text that failed validation.
        text: String,
    },
    /// Too many items in a list.
    TooManyItems {
        /// Source span where the limit was exceeded.
        span: Span,
        /// Configured maximum item count.
        limit: usize,
    },
    /// Invalid declaration/construct.
    InvalidConstruct {
        /// Source span of the invalid construct.
        span: Span,
        /// Description of why the construct is invalid.
        message: String,
    },
}

impl fmt::Display for ShaderDslError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySource => f.write_str("shader DSL source is empty"),
            Self::SourceTooLarge { limit, actual } => write!(
                f,
                "shader DSL source is too large: {actual} bytes exceeds {limit}-byte limit"
            ),
            Self::InvalidCharacter { span, byte } => {
                write!(f, "invalid byte 0x{byte:02X} at {span}")
            }
            Self::UnterminatedComment { span } => write!(f, "unterminated block comment at {span}"),
            Self::UnterminatedString { span } => write!(f, "unterminated string literal at {span}"),
            Self::TooManyTokens { limit, actual } => write!(
                f,
                "shader DSL has too many tokens: {actual} exceeds limit {limit}"
            ),
            Self::NestingTooDeep { span, limit } => {
                write!(f, "nesting is too deep at {span} (limit {limit})")
            }
            Self::UnexpectedToken {
                span,
                found,
                expected,
            } => write!(
                f,
                "unexpected token '{found}' at {span}, expected {expected}"
            ),
            Self::UnexpectedEof { expected } => {
                write!(f, "unexpected end of input, expected {expected}")
            }
            Self::UnknownType { span, name } => write!(f, "unknown type '{name}' at {span}"),
            Self::UnknownIdentifier { span, name } => {
                write!(f, "unknown identifier '{name}' at {span}")
            }
            Self::DuplicateDeclaration { span, name } => {
                write!(f, "duplicate declaration '{name}' at {span}")
            }
            Self::InvalidNumber { span, text } => {
                write!(f, "invalid numeric literal '{text}' at {span}")
            }
            Self::TooManyItems { span, limit } => {
                write!(f, "too many items at {span} (limit {limit})")
            }
            Self::InvalidConstruct { span, message } => {
                write!(f, "invalid construct at {span}: {message}")
            }
        }
    }
}

impl std::error::Error for ShaderDslError {}

#[derive(Clone, Debug, PartialEq)]
enum TokenKind {
    Ident(String),
    Number(String),
    String(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semicolon,
    Colon,
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Eq,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
    Arrow,
    Eof,
}

impl TokenKind {
    fn describe(&self) -> String {
        match self {
            Self::Ident(s) | Self::Number(s) | Self::String(s) => s.clone(),
            Self::LParen => "(".to_owned(),
            Self::RParen => ")".to_owned(),
            Self::LBrace => "{".to_owned(),
            Self::RBrace => "}".to_owned(),
            Self::LBracket => "[".to_owned(),
            Self::RBracket => "]".to_owned(),
            Self::Comma => ",".to_owned(),
            Self::Semicolon => ";".to_owned(),
            Self::Colon => ":".to_owned(),
            Self::Dot => ".".to_owned(),
            Self::Plus => "+".to_owned(),
            Self::Minus => "-".to_owned(),
            Self::Star => "*".to_owned(),
            Self::Slash => "/".to_owned(),
            Self::Percent => "%".to_owned(),
            Self::Eq => "=".to_owned(),
            Self::EqEq => "==".to_owned(),
            Self::NotEq => "!=".to_owned(),
            Self::Lt => "<".to_owned(),
            Self::Le => "<=".to_owned(),
            Self::Gt => ">".to_owned(),
            Self::Ge => ">=".to_owned(),
            Self::AndAnd => "&&".to_owned(),
            Self::OrOr => "||".to_owned(),
            Self::Bang => "!".to_owned(),
            Self::Arrow => "->".to_owned(),
            Self::Eof => "<eof>".to_owned(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Token {
    kind: TokenKind,
    span: Span,
}

fn is_ident_continue(ch: char) -> bool {
    ch == '_' || ch.is_ascii_alphanumeric()
}

struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
    column: usize,
    tokens: Vec<Token>,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
            line: 1,
            column: 1,
            tokens: Vec::new(),
        }
    }

    fn span(&self) -> Span {
        Span::new(self.line, self.column, self.pos)
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }
    fn peek_next(&self) -> Option<u8> {
        self.src.get(self.pos + 1).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = *self.src.get(self.pos)?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.column = 1;
        } else {
            self.column += 1;
        }
        Some(b)
    }

    fn push(&mut self, kind: TokenKind, span: Span) -> Result<(), ShaderDslError> {
        if self.tokens.len() >= MAX_DSL_TOKENS {
            return Err(ShaderDslError::TooManyTokens {
                limit: MAX_DSL_TOKENS,
                actual: self.tokens.len() + 1,
            });
        }
        self.tokens.push(Token { kind, span });
        Ok(())
    }

    fn lex(mut self) -> Result<Vec<Token>, ShaderDslError> {
        while let Some(b) = self.peek() {
            let span = self.span();
            match b {
                b' ' | b'\t' | b'\r' | b'\n' => {
                    self.bump();
                }
                b'/' if self.peek_next() == Some(b'/') => {
                    self.bump();
                    self.bump();
                    while let Some(c) = self.peek() {
                        if c == b'\n' {
                            break;
                        }
                        self.bump();
                    }
                }
                b'/' if self.peek_next() == Some(b'*') => {
                    let start = span;
                    self.bump();
                    self.bump();
                    let mut closed = false;
                    while let Some(c) = self.bump() {
                        if c == b'*' && self.peek() == Some(b'/') {
                            self.bump();
                            closed = true;
                            break;
                        }
                    }
                    if !closed {
                        return Err(ShaderDslError::UnterminatedComment { span: start });
                    }
                }
                b'(' | b')' | b'{' | b'}' | b'[' | b']' | b',' | b';' | b':' | b'.' | b'+'
                | b'*' | b'/' | b'%' => {
                    self.bump();
                    let kind = simple_punct_token(b)
                        .ok_or(ShaderDslError::InvalidCharacter { span, byte: b })?;
                    self.push(kind, span)?;
                }
                b'-' | b'=' | b'!' | b'<' | b'>' => {
                    self.lex_operator(b, span)?;
                }
                b'&' if self.peek_next() == Some(b'&') => {
                    self.bump();
                    self.bump();
                    self.push(TokenKind::AndAnd, span)?;
                }
                b'|' if self.peek_next() == Some(b'|') => {
                    self.bump();
                    self.bump();
                    self.push(TokenKind::OrOr, span)?;
                }
                b'"' => self.lex_string_literal(span)?,
                b'0'..=b'9' => self.lex_number_literal(span)?,
                b'a'..=b'z' | b'A'..=b'Z' | b'_' => self.lex_identifier(span)?,
                _ => return Err(ShaderDslError::InvalidCharacter { span, byte: b }),
            }
        }
        let end = self.span();
        self.push(TokenKind::Eof, end)?;
        Ok(self.tokens)
    }

    fn lex_operator(&mut self, b: u8, span: Span) -> Result<(), ShaderDslError> {
        self.bump();
        let kind = match b {
            b'-' if self.peek() == Some(b'>') => {
                self.bump();
                TokenKind::Arrow
            }
            b'-' => TokenKind::Minus,
            b'=' if self.peek() == Some(b'=') => {
                self.bump();
                TokenKind::EqEq
            }
            b'=' => TokenKind::Eq,
            b'!' if self.peek() == Some(b'=') => {
                self.bump();
                TokenKind::NotEq
            }
            b'!' => TokenKind::Bang,
            b'<' if self.peek() == Some(b'=') => {
                self.bump();
                TokenKind::Le
            }
            b'<' => TokenKind::Lt,
            b'>' if self.peek() == Some(b'=') => {
                self.bump();
                TokenKind::Ge
            }
            b'>' => TokenKind::Gt,
            _ => {
                return Err(ShaderDslError::InvalidCharacter {
                    span: self.span(),
                    byte: b,
                })
            }
        };
        self.push(kind, span)
    }

    fn lex_string_literal(&mut self, span: Span) -> Result<(), ShaderDslError> {
        self.bump();
        let mut s = String::new();
        let mut closed = false;
        while let Some(c) = self.peek() {
            if c == b'"' {
                self.bump();
                closed = true;
                break;
            }
            if c == b'\\' {
                self.bump();
                let Some(esc) = self.bump() else {
                    return Err(ShaderDslError::UnterminatedString { span });
                };
                match esc {
                    b'n' => s.push('\n'),
                    b't' => s.push('\t'),
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    other => {
                        return Err(ShaderDslError::InvalidCharacter {
                            span: self.span(),
                            byte: other,
                        })
                    }
                }
                continue;
            }
            if !(0x20..=0x7E).contains(&c) {
                return Err(ShaderDslError::InvalidCharacter {
                    span: self.span(),
                    byte: c,
                });
            }
            self.bump();
            s.push(char::from(c));
        }
        if !closed {
            return Err(ShaderDslError::UnterminatedString { span });
        }
        self.push(TokenKind::String(s), span)
    }

    fn lex_number_literal(&mut self, span: Span) -> Result<(), ShaderDslError> {
        let mut text = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == b'.' || c == b'e' || c == b'E' || c == b'+' || c == b'-' {
                // keep sign only in exponent context
                if (c == b'+' || c == b'-') && !matches!(text.as_bytes().last(), Some(b'e' | b'E'))
                {
                    break;
                }
                text.push(char::from(c));
                self.bump();
            } else {
                break;
            }
        }
        validate_number(&text, span)?;
        self.push(TokenKind::Number(text), span)
    }

    fn lex_identifier(&mut self, span: Span) -> Result<(), ShaderDslError> {
        let mut text = String::new();
        while let Some(c) = self.peek() {
            let ch = char::from(c);
            if is_ident_continue(ch) {
                text.push(ch);
                self.bump();
            } else {
                break;
            }
        }
        self.push(TokenKind::Ident(text), span)
    }
}

fn simple_punct_token(b: u8) -> Option<TokenKind> {
    match b {
        b'(' => Some(TokenKind::LParen),
        b')' => Some(TokenKind::RParen),
        b'{' => Some(TokenKind::LBrace),
        b'}' => Some(TokenKind::RBrace),
        b'[' => Some(TokenKind::LBracket),
        b']' => Some(TokenKind::RBracket),
        b',' => Some(TokenKind::Comma),
        b';' => Some(TokenKind::Semicolon),
        b':' => Some(TokenKind::Colon),
        b'.' => Some(TokenKind::Dot),
        b'+' => Some(TokenKind::Plus),
        b'*' => Some(TokenKind::Star),
        b'/' => Some(TokenKind::Slash),
        b'%' => Some(TokenKind::Percent),
        _ => None,
    }
}

fn validate_number(text: &str, span: Span) -> Result<(), ShaderDslError> {
    let parsed: f64 = text.parse().map_err(|_| ShaderDslError::InvalidNumber {
        span,
        text: text.to_owned(),
    })?;
    if !parsed.is_finite() {
        return Err(ShaderDslError::InvalidNumber {
            span,
            text: text.to_owned(),
        });
    }
    Ok(())
}
#[derive(Clone, Debug, Eq, PartialEq)]
/// Shader DSL scalar, vector, matrix, and opaque types.
pub enum DslType {
    /// 32-bit floating-point scalar.
    Float,
    /// 32-bit signed integer scalar.
    Int,
    /// Boolean scalar.
    Bool,
    /// Two-component float vector.
    Vec2,
    /// Three-component float vector.
    Vec3,
    /// Four-component float vector.
    Vec4,
    /// 3x3 float matrix.
    Mat3,
    /// 4x4 float matrix.
    Mat4,
    /// 2D texture sampler.
    Sampler2D,
    /// User-defined struct type with the given name.
    Struct(String),
}

impl DslType {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "float" => Some(Self::Float),
            "int" => Some(Self::Int),
            "bool" => Some(Self::Bool),
            "vec2" => Some(Self::Vec2),
            "vec3" => Some(Self::Vec3),
            "vec4" => Some(Self::Vec4),
            "mat3" => Some(Self::Mat3),
            "mat4" => Some(Self::Mat4),
            "sampler2D" => Some(Self::Sampler2D),
            _ => None,
        }
    }

    fn glsl_name(&self) -> String {
        match self {
            Self::Float => "float".to_owned(),
            Self::Int => "int".to_owned(),
            Self::Bool => "bool".to_owned(),
            Self::Vec2 => "vec2".to_owned(),
            Self::Vec3 => "vec3".to_owned(),
            Self::Vec4 => "vec4".to_owned(),
            Self::Mat3 => "mat3".to_owned(),
            Self::Mat4 => "mat4".to_owned(),
            Self::Sampler2D => "sampler2D".to_owned(),
            Self::Struct(name) => name.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
/// A top-level uniform, attribute, varying, or output declaration.
pub struct Decl {
    /// Declaration kind.
    pub kind: DeclKind,
    /// Declared DSL type.
    pub ty: DslType,
    /// Declared identifier name.
    pub name: String,
    /// Source span of the declaration.
    pub span: Span,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Kind of a top-level shader stage declaration.
pub enum DeclKind {
    /// Uniform input declaration.
    Uniform,
    /// Per-vertex attribute declaration.
    Attribute,
    /// Varying passed between vertex and fragment stages.
    Varying,
    /// Fragment output declaration.
    Output,
}

#[derive(Clone, Debug, PartialEq)]
/// One field of a user-defined struct.
pub struct StructField {
    /// Field type.
    pub ty: DslType,
    /// Field name.
    pub name: String,
    /// Source span of the field.
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
/// User-defined struct definition.
pub struct StructDef {
    /// Struct name.
    pub name: String,
    /// Ordered struct fields.
    pub fields: Vec<StructField>,
    /// Source span of the struct definition.
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
/// Function parameter definition.
pub struct Param {
    /// Parameter type.
    pub ty: DslType,
    /// Parameter name.
    pub name: String,
    /// Source span of the parameter.
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
/// User function definition.
pub struct FunctionDef {
    /// Function name.
    pub name: String,
    /// Ordered function parameters.
    pub params: Vec<Param>,
    /// Optional return type; `None` means void.
    pub return_type: Option<DslType>,
    /// Function body statements.
    pub body: Vec<Stmt>,
    /// Source span of the function definition.
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
/// Statement in a function body or shader stage.
pub enum Stmt {
    /// Local variable declaration with optional initializer.
    Let {
        /// Declared variable type.
        ty: DslType,
        /// Variable name.
        name: String,
        /// Optional initializer expression.
        value: Option<Expr>,
        /// Source span of the declaration.
        span: Span,
    },
    /// Assignment to a variable or member target.
    Assign {
        /// Assignment target expression.
        target: Expr,
        /// Assigned value expression.
        value: Expr,
        /// Source span of the assignment.
        span: Span,
    },
    /// Return statement with optional value.
    Return {
        /// Optional returned expression.
        value: Option<Expr>,
        /// Source span of the return statement.
        span: Span,
    },
    /// Conditional statement with then and else branches.
    If {
        /// Condition expression.
        cond: Expr,
        /// Statements executed when the condition is true.
        then_body: Vec<Stmt>,
        /// Statements executed when the condition is false.
        else_body: Vec<Stmt>,
        /// Source span of the conditional.
        span: Span,
    },
    /// Expression statement.
    Expr {
        /// Expression to evaluate.
        expr: Expr,
        /// Source span of the expression.
        span: Span,
    },
    /// Scoped block of statements.
    Block {
        /// Statements inside the block.
        body: Vec<Stmt>,
        /// Source span of the block.
        span: Span,
    },
}

#[derive(Clone, Debug, PartialEq)]
/// Expression node in the shader DSL AST.
pub enum Expr {
    /// Numeric literal text and source span.
    Number(String, Span),
    /// Boolean literal and source span.
    Bool(bool, Span),
    /// Identifier and source span.
    Ident(String, Span),
    /// Unary operation.
    Unary {
        /// Unary operator.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<Expr>,
        /// Source span of the unary expression.
        span: Span,
    },
    /// Binary operation.
    Binary {
        /// Binary operator.
        op: BinaryOp,
        /// Left operand.
        left: Box<Expr>,
        /// Right operand.
        right: Box<Expr>,
        /// Source span of the binary expression.
        span: Span,
    },
    /// Function or intrinsic call.
    Call {
        /// Callee name.
        callee: String,
        /// Call argument expressions.
        args: Vec<Expr>,
        /// Source span of the call.
        span: Span,
    },
    /// Struct or vector member access.
    Member {
        /// Object expression.
        object: Box<Expr>,
        /// Member field name.
        field: String,
        /// Source span of the member access.
        span: Span,
    },
    /// Parenthesized expression and source span.
    Paren(Box<Expr>, Span),
}

impl Expr {
    fn span(&self) -> Span {
        match self {
            Self::Number(_, s)
            | Self::Bool(_, s)
            | Self::Ident(_, s)
            | Self::Unary { span: s, .. }
            | Self::Binary { span: s, .. }
            | Self::Call { span: s, .. }
            | Self::Member { span: s, .. }
            | Self::Paren(_, s) => *s,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Unary operator kind.
pub enum UnaryOp {
    /// Arithmetic negation.
    Neg,
    /// Logical negation.
    Not,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Binary operator kind.
pub enum BinaryOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
    /// Remainder.
    Mod,
    /// Equality comparison.
    Eq,
    /// Inequality comparison.
    NotEq,
    /// Less-than comparison.
    Lt,
    /// Less-than-or-equal comparison.
    Le,
    /// Greater-than comparison.
    Gt,
    /// Greater-than-or-equal comparison.
    Ge,
    /// Logical AND.
    And,
    /// Logical OR.
    Or,
}

#[derive(Clone, Debug, Default, PartialEq)]
/// Parsed shader DSL program ready for deterministic GLSL code generation.
pub struct ShaderDslProgram {
    /// Optional `shader` name declaration.
    pub name: Option<String>,
    /// Top-level uniform/attribute/varying/output declarations.
    pub decls: Vec<Decl>,
    /// Struct definitions.
    pub structs: Vec<StructDef>,
    /// Function definitions.
    pub functions: Vec<FunctionDef>,
    /// Vertex stage statements.
    pub vertex: Vec<Stmt>,
    /// Fragment stage statements.
    pub fragment: Vec<Stmt>,
}
struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    nesting: usize,
    eof: Token,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        let eof_span = if tokens.is_empty() {
            Span::new(1, 1, 0)
        } else {
            tokens[tokens.len() - 1].span
        };
        // Keep a private EOF token so parser lookups never need to unwrap.
        let eof = Token {
            kind: TokenKind::Eof,
            span: eof_span,
        };
        Self {
            tokens,
            pos: 0,
            nesting: 0,
            eof,
        }
    }

    fn peek(&self) -> &Token {
        match self.tokens.get(self.pos) {
            Some(token) => token,
            None => &self.eof,
        }
    }
    fn at_eof(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Eof)
    }
    fn bump(&mut self) -> Token {
        let t = self.peek().clone();
        if !self.at_eof() {
            self.pos += 1;
        }
        t
    }

    fn expect_ident(&mut self, expected: &str) -> Result<(String, Span), ShaderDslError> {
        let t = self.bump();
        match t.kind {
            TokenKind::Ident(s) => Ok((s, t.span)),
            other => Err(ShaderDslError::UnexpectedToken {
                span: t.span,
                found: other.describe(),
                expected: expected.to_owned(),
            }),
        }
    }

    fn expect_punct(
        &mut self,
        expected: &TokenKind,
        expected_text: &str,
    ) -> Result<Span, ShaderDslError> {
        let t = self.bump();
        if std::mem::discriminant(&t.kind) == std::mem::discriminant(expected) {
            Ok(t.span)
        } else {
            Err(ShaderDslError::UnexpectedToken {
                span: t.span,
                found: t.kind.describe(),
                expected: expected_text.to_owned(),
            })
        }
    }

    fn enter(&mut self, span: Span) -> Result<(), ShaderDslError> {
        if self.nesting >= MAX_DSL_NESTING {
            return Err(ShaderDslError::NestingTooDeep {
                span,
                limit: MAX_DSL_NESTING,
            });
        }
        self.nesting += 1;
        Ok(())
    }
    fn leave(&mut self) {
        if self.nesting > 0 {
            self.nesting -= 1;
        }
    }

    fn parse_program(mut self) -> Result<ShaderDslProgram, ShaderDslError> {
        let mut program = ShaderDslProgram::default();
        // Optional wrapper: shader "name" { ... }
        if let TokenKind::Ident(name) = &self.peek().kind {
            if name == "shader" {
                self.bump();
                if let TokenKind::String(s) = &self.peek().kind {
                    program.name = Some(s.clone());
                    self.bump();
                }
                let span = self.expect_punct(&TokenKind::LBrace, "{")?;
                self.enter(span)?;
                self.parse_body(&mut program, true)?;
                self.expect_punct(&TokenKind::RBrace, "}")?;
                self.leave();
                if !self.at_eof() {
                    let t = self.peek().clone();
                    return Err(ShaderDslError::UnexpectedToken {
                        span: t.span,
                        found: t.kind.describe(),
                        expected: "<eof>".to_owned(),
                    });
                }
                return Ok(program);
            }
        }
        self.parse_body(&mut program, false)?;
        if !self.at_eof() {
            let t = self.peek().clone();
            return Err(ShaderDslError::UnexpectedToken {
                span: t.span,
                found: t.kind.describe(),
                expected: "<eof>".to_owned(),
            });
        }
        Ok(program)
    }

    fn parse_body(
        &mut self,
        program: &mut ShaderDslProgram,
        in_braces: bool,
    ) -> Result<(), ShaderDslError> {
        let mut count = 0usize;
        while !self.at_eof() {
            if in_braces && matches!(self.peek().kind, TokenKind::RBrace) {
                break;
            }
            count += 1;
            if count > MAX_DSL_ITEMS {
                return Err(ShaderDslError::TooManyItems {
                    span: self.peek().span,
                    limit: MAX_DSL_ITEMS,
                });
            }
            let (kw, span) = match &self.peek().kind {
                TokenKind::Ident(s) => (s.clone(), self.peek().span),
                other => {
                    return Err(ShaderDslError::UnexpectedToken {
                        span: self.peek().span,
                        found: other.describe(),
                        expected: "declaration".to_owned(),
                    })
                }
            };
            match kw.as_str() {
                "uniform" | "attribute" | "varying" | "output" => {
                    self.bump();
                    let decl = self.parse_decl(
                        match kw.as_str() {
                            "uniform" => DeclKind::Uniform,
                            "attribute" => DeclKind::Attribute,
                            "varying" => DeclKind::Varying,
                            _ => DeclKind::Output,
                        },
                        span,
                        program,
                    )?;
                    program.decls.push(decl);
                }
                "struct" => {
                    self.bump();
                    program.structs.push(self.parse_struct(span, program)?);
                }
                "fn" => {
                    self.bump();
                    program.functions.push(self.parse_function(span, program)?);
                }
                "vertex" => {
                    self.bump();
                    let stmts = self.parse_block()?;
                    if !program.vertex.is_empty() {
                        return Err(ShaderDslError::DuplicateDeclaration {
                            span,
                            name: "vertex".to_owned(),
                        });
                    }
                    program.vertex = stmts;
                }
                "fragment" => {
                    self.bump();
                    let stmts = self.parse_block()?;
                    if !program.fragment.is_empty() {
                        return Err(ShaderDslError::DuplicateDeclaration {
                            span,
                            name: "fragment".to_owned(),
                        });
                    }
                    program.fragment = stmts;
                }
                _ => {
                    return Err(ShaderDslError::UnexpectedToken {
                        span,
                        found: kw,
                        expected: "uniform|attribute|varying|output|struct|fn|vertex|fragment"
                            .to_owned(),
                    })
                }
            }
        }
        Ok(())
    }

    fn parse_type(
        &mut self,
        _program: &ShaderDslProgram,
    ) -> Result<(DslType, Span), ShaderDslError> {
        // Accept any identifier as a (possibly forward-referenced) struct type here.
        // Unknown types are rejected later by `validate_type_exists` with a span.
        self.parse_type_loose()
    }

    fn parse_type_loose(&mut self) -> Result<(DslType, Span), ShaderDslError> {
        let (name, span) = self.expect_ident("type")?;
        if let Some(t) = DslType::from_name(&name) {
            return Ok((t, span));
        }
        Ok((DslType::Struct(name), span))
    }
    fn parse_decl(
        &mut self,
        kind: DeclKind,
        span: Span,
        program: &ShaderDslProgram,
    ) -> Result<Decl, ShaderDslError> {
        let (ty, _) = self.parse_type(program)?;
        let (name, name_span) = self.expect_ident("declaration name")?;
        self.expect_punct(&TokenKind::Semicolon, ";")?;
        if is_duplicate_name(program, &name) {
            return Err(ShaderDslError::DuplicateDeclaration {
                span: name_span,
                name,
            });
        }
        Ok(Decl {
            kind,
            ty,
            name,
            span,
        })
    }

    fn parse_struct(
        &mut self,
        span: Span,
        program: &ShaderDslProgram,
    ) -> Result<StructDef, ShaderDslError> {
        let (name, name_span) = self.expect_ident("struct name")?;
        if is_duplicate_name(program, &name) || program.structs.iter().any(|s| s.name == name) {
            return Err(ShaderDslError::DuplicateDeclaration {
                span: name_span,
                name,
            });
        }
        let brace = self.expect_punct(&TokenKind::LBrace, "{")?;
        self.enter(brace)?;
        let mut fields = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if fields.len() >= MAX_DSL_ITEMS {
                return Err(ShaderDslError::TooManyItems {
                    span: self.peek().span,
                    limit: MAX_DSL_ITEMS,
                });
            }
            let (ty, _) = self.parse_type_loose()?;
            let (field_name, fspan) = self.expect_ident("field name")?;
            if fields.iter().any(|f: &StructField| f.name == field_name) {
                return Err(ShaderDslError::DuplicateDeclaration {
                    span: fspan,
                    name: field_name,
                });
            }
            self.expect_punct(&TokenKind::Semicolon, ";")?;
            fields.push(StructField {
                ty,
                name: field_name,
                span: fspan,
            });
            if self.at_eof() {
                return Err(ShaderDslError::UnexpectedEof {
                    expected: "}".to_owned(),
                });
            }
        }
        self.expect_punct(&TokenKind::RBrace, "}")?;
        self.leave();
        // optional semicolon after struct
        if matches!(self.peek().kind, TokenKind::Semicolon) {
            self.bump();
        }
        if fields.is_empty() {
            return Err(ShaderDslError::InvalidConstruct {
                span,
                message: "struct must have at least one field".to_owned(),
            });
        }
        Ok(StructDef { name, fields, span })
    }

    fn parse_function(
        &mut self,
        span: Span,
        program: &ShaderDslProgram,
    ) -> Result<FunctionDef, ShaderDslError> {
        let (name, name_span) = self.expect_ident("function name")?;
        if is_duplicate_name(program, &name) || program.functions.iter().any(|f| f.name == name) {
            return Err(ShaderDslError::DuplicateDeclaration {
                span: name_span,
                name,
            });
        }
        let lparen = self.expect_punct(&TokenKind::LParen, "(")?;
        self.enter(lparen)?;
        let mut params = Vec::new();
        if !matches!(self.peek().kind, TokenKind::RParen) {
            loop {
                if params.len() >= MAX_DSL_ITEMS {
                    return Err(ShaderDslError::TooManyItems {
                        span: self.peek().span,
                        limit: MAX_DSL_ITEMS,
                    });
                }
                let (ty, _) = self.parse_type_loose()?;
                let (pname, pspan) = self.expect_ident("parameter name")?;
                if params.iter().any(|p: &Param| p.name == pname) {
                    return Err(ShaderDslError::DuplicateDeclaration {
                        span: pspan,
                        name: pname,
                    });
                }
                params.push(Param {
                    ty,
                    name: pname,
                    span: pspan,
                });
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                    continue;
                }
                break;
            }
        }
        self.expect_punct(&TokenKind::RParen, ")")?;
        self.leave();
        let mut return_type = None;
        if matches!(self.peek().kind, TokenKind::Arrow) {
            self.bump();
            let (ty, _) = self.parse_type_loose()?;
            return_type = Some(ty);
        }
        let body = self.parse_block()?;
        Ok(FunctionDef {
            name,
            params,
            return_type,
            body,
            span,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ShaderDslError> {
        let span = self.expect_punct(&TokenKind::LBrace, "{")?;
        self.enter(span)?;
        let mut stmts = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(ShaderDslError::UnexpectedEof {
                    expected: "}".to_owned(),
                });
            }
            if stmts.len() >= MAX_DSL_ITEMS {
                return Err(ShaderDslError::TooManyItems {
                    span: self.peek().span,
                    limit: MAX_DSL_ITEMS,
                });
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect_punct(&TokenKind::RBrace, "}")?;
        self.leave();
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ShaderDslError> {
        match &self.peek().kind {
            TokenKind::Ident(kw) if kw == "let" => {
                let span = self.bump().span;
                let (ty, _) = self.parse_type_loose()?;
                let (name, _) = self.expect_ident("variable name")?;
                let mut value = None;
                if matches!(self.peek().kind, TokenKind::Eq) {
                    self.bump();
                    value = Some(self.parse_expr()?);
                }
                self.expect_punct(&TokenKind::Semicolon, ";")?;
                Ok(Stmt::Let {
                    ty,
                    name,
                    value,
                    span,
                })
            }
            TokenKind::Ident(kw) if kw == "return" => {
                let span = self.bump().span;
                let value = if matches!(self.peek().kind, TokenKind::Semicolon) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect_punct(&TokenKind::Semicolon, ";")?;
                Ok(Stmt::Return { value, span })
            }
            TokenKind::Ident(kw) if kw == "if" => {
                let span = self.bump().span;
                self.expect_punct(&TokenKind::LParen, "(")?;
                let cond = self.parse_expr()?;
                self.expect_punct(&TokenKind::RParen, ")")?;
                let then_body = self.parse_block()?;
                let mut else_body = Vec::new();
                if let TokenKind::Ident(kw) = &self.peek().kind {
                    if kw == "else" {
                        self.bump();
                        if let TokenKind::Ident(next) = &self.peek().kind {
                            if next == "if" {
                                else_body.push(self.parse_stmt()?);
                            } else {
                                return Err(ShaderDslError::UnexpectedToken {
                                    span: self.peek().span,
                                    found: next.clone(),
                                    expected: "{ or if".to_owned(),
                                });
                            }
                        } else {
                            else_body = self.parse_block()?;
                        }
                    }
                }
                Ok(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    span,
                })
            }
            TokenKind::LBrace => {
                let span = self.peek().span;
                let body = self.parse_block()?;
                Ok(Stmt::Block { body, span })
            }
            _ => {
                // assignment or expr stmt. Parse expression, then look for '='.
                let expr = self.parse_expr()?;
                if matches!(self.peek().kind, TokenKind::Eq) {
                    let span = expr.span();
                    self.bump();
                    let value = self.parse_expr()?;
                    self.expect_punct(&TokenKind::Semicolon, ";")?;
                    return Ok(Stmt::Assign {
                        target: expr,
                        value,
                        span,
                    });
                }
                let span = expr.span();
                self.expect_punct(&TokenKind::Semicolon, ";")?;
                Ok(Stmt::Expr { expr, span })
            }
        }
    }
    fn parse_expr(&mut self) -> Result<Expr, ShaderDslError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, ShaderDslError> {
        let mut left = self.parse_and()?;
        while matches!(self.peek().kind, TokenKind::OrOr) {
            let op_span = self.bump().span;
            let right = self.parse_and()?;
            left = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }
        Ok(left)
    }
    fn parse_and(&mut self) -> Result<Expr, ShaderDslError> {
        let mut left = self.parse_eq()?;
        while matches!(self.peek().kind, TokenKind::AndAnd) {
            let op_span = self.bump().span;
            let right = self.parse_eq()?;
            left = Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }
        Ok(left)
    }
    fn parse_eq(&mut self) -> Result<Expr, ShaderDslError> {
        let mut left = self.parse_cmp()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::EqEq => BinaryOp::Eq,
                TokenKind::NotEq => BinaryOp::NotEq,
                _ => break,
            };
            let op_span = self.bump().span;
            let right = self.parse_cmp()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }
        Ok(left)
    }
    fn parse_cmp(&mut self) -> Result<Expr, ShaderDslError> {
        let mut left = self.parse_add()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Lt => BinaryOp::Lt,
                TokenKind::Le => BinaryOp::Le,
                TokenKind::Gt => BinaryOp::Gt,
                TokenKind::Ge => BinaryOp::Ge,
                _ => break,
            };
            let op_span = self.bump().span;
            let right = self.parse_add()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }
        Ok(left)
    }
    fn parse_add(&mut self) -> Result<Expr, ShaderDslError> {
        let mut left = self.parse_mul()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            let op_span = self.bump().span;
            let right = self.parse_mul()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }
        Ok(left)
    }
    fn parse_mul(&mut self) -> Result<Expr, ShaderDslError> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                TokenKind::Percent => BinaryOp::Mod,
                _ => break,
            };
            let op_span = self.bump().span;
            let right = self.parse_unary()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }
        Ok(left)
    }
    fn parse_unary(&mut self) -> Result<Expr, ShaderDslError> {
        match self.peek().kind {
            TokenKind::Minus => {
                let span = self.bump().span;
                let expr = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(expr),
                    span,
                })
            }
            TokenKind::Bang => {
                let span = self.bump().span;
                let expr = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(expr),
                    span,
                })
            }
            _ => self.parse_postfix(),
        }
    }
    fn parse_postfix(&mut self) -> Result<Expr, ShaderDslError> {
        let mut expr = self.parse_primary()?;
        loop {
            if matches!(self.peek().kind, TokenKind::Dot) {
                self.bump();
                let (field, span) = self.expect_ident("field name")?;
                expr = Expr::Member {
                    object: Box::new(expr),
                    field,
                    span,
                };
                continue;
            }
            break;
        }
        Ok(expr)
    }
    fn parse_primary(&mut self) -> Result<Expr, ShaderDslError> {
        let t = self.peek().clone();
        match t.kind {
            TokenKind::Number(n) => {
                self.bump();
                Ok(Expr::Number(n, t.span))
            }
            TokenKind::Ident(name) => {
                self.bump();
                if name == "true" {
                    return Ok(Expr::Bool(true, t.span));
                }
                if name == "false" {
                    return Ok(Expr::Bool(false, t.span));
                }
                if name == "NaN" || name == "inf" || name == "Infinity" {
                    return Err(ShaderDslError::InvalidNumber {
                        span: t.span,
                        text: name,
                    });
                }
                if matches!(self.peek().kind, TokenKind::LParen) {
                    let lparen = self.bump().span;
                    self.enter(lparen)?;
                    let mut args = Vec::new();
                    if !matches!(self.peek().kind, TokenKind::RParen) {
                        loop {
                            if args.len() >= MAX_DSL_ITEMS {
                                return Err(ShaderDslError::TooManyItems {
                                    span: self.peek().span,
                                    limit: MAX_DSL_ITEMS,
                                });
                            }
                            args.push(self.parse_expr()?);
                            if matches!(self.peek().kind, TokenKind::Comma) {
                                self.bump();
                                continue;
                            }
                            break;
                        }
                    }
                    self.expect_punct(&TokenKind::RParen, ")")?;
                    self.leave();
                    return Ok(Expr::Call {
                        callee: name,
                        args,
                        span: t.span,
                    });
                }
                Ok(Expr::Ident(name, t.span))
            }
            TokenKind::LParen => {
                let span = self.bump().span;
                self.enter(span)?;
                let expr = self.parse_expr()?;
                self.expect_punct(&TokenKind::RParen, ")")?;
                self.leave();
                Ok(Expr::Paren(Box::new(expr), t.span))
            }
            other => Err(ShaderDslError::UnexpectedToken {
                span: t.span,
                found: other.describe(),
                expected: "expression".to_owned(),
            }),
        }
    }
}

fn is_duplicate_name(program: &ShaderDslProgram, name: &str) -> bool {
    program.decls.iter().any(|d| d.name == name)
        || program.structs.iter().any(|s| s.name == name)
        || program.functions.iter().any(|f| f.name == name)
        || name == "vertex" && !program.vertex.is_empty()
        || name == "fragment" && !program.fragment.is_empty()
}
fn validate_program(program: &ShaderDslProgram) -> Result<(), ShaderDslError> {
    // duplicate global names
    let mut seen: Vec<(String, Span)> = Vec::new();
    let mut check = |name: &String, span: Span| -> Result<(), ShaderDslError> {
        if seen.iter().any(|(n, _)| n == name) {
            return Err(ShaderDslError::DuplicateDeclaration {
                span,
                name: name.clone(),
            });
        }
        seen.push((name.clone(), span));
        Ok(())
    };
    for s in &program.structs {
        check(&s.name, s.span)?;
        let mut fields = Vec::new();
        for f in &s.fields {
            if fields.iter().any(|n: &String| n == &f.name) {
                return Err(ShaderDslError::DuplicateDeclaration {
                    span: f.span,
                    name: f.name.clone(),
                });
            }
            validate_type_exists(&f.ty, f.span, program)?;
            fields.push(f.name.clone());
        }
    }
    for d in &program.decls {
        check(&d.name, d.span)?;
        validate_type_exists(&d.ty, d.span, program)?;
    }
    for f in &program.functions {
        check(&f.name, f.span)?;
        for p in &f.params {
            validate_type_exists(&p.ty, p.span, program)?;
        }
        if let Some(rt) = &f.return_type {
            validate_type_exists(rt, f.span, program)?;
        }
        let mut ctx = ValidationContext::new(program);
        for p in &f.params {
            ctx.declare_local(p.name.clone(), p.span)?;
        }
        ctx.validate_stmts(&f.body)?;
    }
    {
        let mut ctx = ValidationContext::new(program);
        ctx.validate_stmts(&program.vertex)?;
    }
    {
        let mut ctx = ValidationContext::new(program);
        ctx.validate_stmts(&program.fragment)?;
    }
    if program.vertex.is_empty() && program.fragment.is_empty() && program.functions.is_empty() {
        return Err(ShaderDslError::InvalidConstruct {
            span: Span::new(1, 1, 0),
            message: "program must contain vertex/fragment block or functions".to_owned(),
        });
    }
    Ok(())
}

fn validate_type_exists(
    ty: &DslType,
    span: Span,
    program: &ShaderDslProgram,
) -> Result<(), ShaderDslError> {
    if let DslType::Struct(name) = ty {
        if !program.structs.iter().any(|s| s.name == *name) {
            return Err(ShaderDslError::UnknownType {
                span,
                name: name.clone(),
            });
        }
    }
    Ok(())
}

struct ValidationContext<'a> {
    program: &'a ShaderDslProgram,
    scopes: Vec<std::collections::BTreeSet<String>>,
    globals: std::collections::BTreeSet<String>,
}

impl<'a> ValidationContext<'a> {
    fn new(program: &'a ShaderDslProgram) -> Self {
        let mut globals = std::collections::BTreeSet::new();
        for d in &program.decls {
            globals.insert(d.name.clone());
        }
        // Common GLSL built-in variables that may be read or written.
        for name in [
            "gl_Position",
            "gl_PointSize",
            "gl_ClipVertex",
            "gl_FragColor",
            "gl_FragData",
            "gl_FragCoord",
            "gl_FrontFacing",
            "gl_PointCoord",
            "gl_VertexID",
            "gl_InstanceID",
            "gl_PrimitiveID",
        ] {
            globals.insert(name.to_owned());
        }
        Self {
            program,
            scopes: vec![std::collections::BTreeSet::new()],
            globals,
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(std::collections::BTreeSet::new());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn is_variable(&self, name: &str) -> bool {
        if self.globals.contains(name) {
            return true;
        }
        self.scopes.iter().any(|s| s.contains(name))
    }

    fn declare_local(&mut self, name: String, span: Span) -> Result<(), ShaderDslError> {
        let top = self
            .scopes
            .last_mut()
            .ok_or_else(|| ShaderDslError::InvalidConstruct {
                span,
                message: "invalid validation scope".to_owned(),
            })?;
        if top.contains(&name) {
            return Err(ShaderDslError::DuplicateDeclaration { span, name });
        }
        top.insert(name);
        Ok(())
    }

    fn validate_stmts(&mut self, stmts: &[Stmt]) -> Result<(), ShaderDslError> {
        for stmt in stmts {
            match stmt {
                Stmt::Let {
                    ty,
                    name,
                    value,
                    span,
                } => {
                    validate_type_exists(ty, *span, self.program)?;
                    if let Some(v) = value {
                        self.validate_expr(v)?;
                    }
                    self.declare_local(name.clone(), *span)?;
                }
                Stmt::Assign {
                    target,
                    value,
                    span,
                } => {
                    self.validate_assign_target(target, *span)?;
                    self.validate_expr(value)?;
                }
                Stmt::Return { value, .. } => {
                    if let Some(v) = value {
                        self.validate_expr(v)?;
                    }
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    self.validate_expr(cond)?;
                    self.push_scope();
                    self.validate_stmts(then_body)?;
                    self.pop_scope();
                    self.push_scope();
                    self.validate_stmts(else_body)?;
                    self.pop_scope();
                }
                Stmt::Expr { expr, .. } => self.validate_expr(expr)?,
                Stmt::Block { body, .. } => {
                    self.push_scope();
                    self.validate_stmts(body)?;
                    self.pop_scope();
                }
            }
        }
        Ok(())
    }

    fn validate_assign_target(&mut self, expr: &Expr, span: Span) -> Result<(), ShaderDslError> {
        match expr {
            Expr::Ident(name, ispan) => {
                if !self.is_variable(name) {
                    return Err(ShaderDslError::UnknownIdentifier {
                        span: *ispan,
                        name: name.clone(),
                    });
                }
                Ok(())
            }
            Expr::Member { object, .. } => self.validate_expr(object),
            _ => Err(ShaderDslError::InvalidConstruct {
                span,
                message: "invalid assignment target".to_owned(),
            }),
        }
    }

    fn validate_expr(&mut self, expr: &Expr) -> Result<(), ShaderDslError> {
        match expr {
            Expr::Number(text, span) => validate_number(text, *span),
            Expr::Bool(_, _) => Ok(()),
            Expr::Ident(name, span) => {
                if !self.is_variable(name) {
                    return Err(ShaderDslError::UnknownIdentifier {
                        span: *span,
                        name: name.clone(),
                    });
                }
                Ok(())
            }
            Expr::Unary { expr, .. } => self.validate_expr(expr),
            Expr::Binary { left, right, .. } => {
                self.validate_expr(left)?;
                self.validate_expr(right)
            }
            Expr::Call { callee, args, span } => {
                // Callee must be a known function/constructor or a builtin.
                if !is_known_callee(callee, self.program) {
                    return Err(ShaderDslError::UnknownIdentifier {
                        span: *span,
                        name: callee.clone(),
                    });
                }
                for a in args {
                    self.validate_expr(a)?;
                }
                Ok(())
            }
            Expr::Member { object, .. } => self.validate_expr(object),
            Expr::Paren(inner, _) => self.validate_expr(inner),
        }
    }
}

fn is_builtin_function(name: &str) -> bool {
    // A conservative allow-list of common GLSL built-in functions. Unknown
    // identifiers used as values are still rejected; unknown callees are
    // rejected unless present in this list or declared by the program.
    matches!(
        name,
        "radians"
            | "degrees"
            | "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "pow"
            | "exp"
            | "log"
            | "exp2"
            | "log2"
            | "sqrt"
            | "inversesqrt"
            | "abs"
            | "sign"
            | "floor"
            | "ceil"
            | "fract"
            | "mod"
            | "min"
            | "max"
            | "clamp"
            | "mix"
            | "step"
            | "smoothstep"
            | "length"
            | "distance"
            | "dot"
            | "cross"
            | "normalize"
            | "reflect"
            | "refract"
            | "faceforward"
            | "matrixCompMult"
            | "outerProduct"
            | "transpose"
            | "determinant"
            | "inverse"
            | "lessThan"
            | "lessThanEqual"
            | "greaterThan"
            | "greaterThanEqual"
            | "equal"
            | "notEqual"
            | "any"
            | "all"
            | "not"
            | "texture2D"
            | "texture2DLod"
            | "textureCube"
            | "texture"
            | "textureLod"
            | "textureGrad"
            | "dFdx"
            | "dFdy"
            | "fwidth"
            | "noise1"
            | "noise2"
            | "noise3"
            | "noise4"
    )
}

fn is_known_callee(name: &str, program: &ShaderDslProgram) -> bool {
    if DslType::from_name(name).is_some() {
        return true;
    }
    if program.structs.iter().any(|s| s.name == name) {
        return true;
    }
    if program.functions.iter().any(|f| f.name == name) {
        return true;
    }
    // Common GLSL type constructors not represented in DslType.
    if matches!(
        name,
        "mat2"
            | "mat2x2"
            | "mat2x3"
            | "mat2x4"
            | "mat3x2"
            | "mat3x4"
            | "mat4x2"
            | "mat4x3"
            | "ivec2"
            | "ivec3"
            | "ivec4"
            | "bvec2"
            | "bvec3"
            | "bvec4"
            | "uint"
            | "uvec2"
            | "uvec3"
            | "uvec4"
    ) {
        return true;
    }
    is_builtin_function(name)
}
fn emit_type(ty: &DslType) -> String {
    ty.glsl_name()
}

fn emit_expr(expr: &Expr) -> String {
    match expr {
        Expr::Number(n, _) => n.clone(),
        Expr::Bool(v, _) => {
            if *v {
                "true".to_owned()
            } else {
                "false".to_owned()
            }
        }
        Expr::Ident(name, _) => name.clone(),
        Expr::Unary { op, expr, .. } => {
            let inner = emit_expr(expr);
            match op {
                UnaryOp::Neg => format!("(-{inner})"),
                UnaryOp::Not => format!("(!{inner})"),
            }
        }
        Expr::Binary {
            op, left, right, ..
        } => {
            let l = emit_expr(left);
            let r = emit_expr(right);
            let op = match op {
                BinaryOp::Add => "+",
                BinaryOp::Sub => "-",
                BinaryOp::Mul => "*",
                BinaryOp::Div => "/",
                BinaryOp::Mod => "%",
                BinaryOp::Eq => "==",
                BinaryOp::NotEq => "!=",
                BinaryOp::Lt => "<",
                BinaryOp::Le => "<=",
                BinaryOp::Gt => ">",
                BinaryOp::Ge => ">=",
                BinaryOp::And => "&&",
                BinaryOp::Or => "||",
            };
            format!("({l} {op} {r})")
        }
        Expr::Call { callee, args, .. } => {
            let mut out = String::new();
            out.push_str(callee);
            out.push('(');
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&emit_expr(a));
            }
            out.push(')');
            out
        }
        Expr::Member { object, field, .. } => format!("{}.{}", emit_expr(object), field),
        Expr::Paren(inner, _) => format!("({})", emit_expr(inner)),
    }
}

fn emit_stmt(stmt: &Stmt, indent: usize, out: &mut String) {
    let pad = "  ".repeat(indent);
    match stmt {
        Stmt::Let {
            ty, name, value, ..
        } => {
            out.push_str(&pad);
            out.push_str(&emit_type(ty));
            out.push(' ');
            out.push_str(name);
            if let Some(v) = value {
                out.push_str(" = ");
                out.push_str(&emit_expr(v));
            }
            out.push_str(";\n");
        }
        Stmt::Assign { target, value, .. } => {
            out.push_str(&pad);
            out.push_str(&emit_expr(target));
            out.push_str(" = ");
            out.push_str(&emit_expr(value));
            out.push_str(";\n");
        }
        Stmt::Return { value, .. } => {
            out.push_str(&pad);
            out.push_str("return");
            if let Some(v) = value {
                out.push(' ');
                out.push_str(&emit_expr(v));
            }
            out.push_str(";\n");
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            out.push_str(&pad);
            out.push_str("if (");
            out.push_str(&emit_expr(cond));
            out.push_str(") {\n");
            for s in then_body {
                emit_stmt(s, indent + 1, out);
            }
            out.push_str(&pad);
            out.push('}');
            if !else_body.is_empty() {
                out.push_str(" else {\n");
                for s in else_body {
                    emit_stmt(s, indent + 1, out);
                }
                out.push_str(&pad);
                out.push('}');
            }
            out.push('\n');
        }
        Stmt::Expr { expr, .. } => {
            out.push_str(&pad);
            out.push_str(&emit_expr(expr));
            out.push_str(";\n");
        }
        Stmt::Block { body, .. } => {
            out.push_str(&pad);
            out.push_str("{\n");
            for s in body {
                emit_stmt(s, indent + 1, out);
            }
            out.push_str(&pad);
            out.push_str("}\n");
        }
    }
}

fn emit_decl(decl: &Decl, stage: Stage, target: ShaderTarget) -> Option<String> {
    let qualifier = match (decl.kind, stage, target) {
        (DeclKind::Uniform, _, _) => "uniform".to_owned(),
        (DeclKind::Attribute, Stage::Vertex, ShaderTarget::Glsl120) => "attribute".to_owned(),
        (DeclKind::Attribute, Stage::Vertex, ShaderTarget::Glsl330)
        | (DeclKind::Varying, Stage::Fragment, ShaderTarget::Glsl330) => "in".to_owned(),
        (DeclKind::Varying, _, ShaderTarget::Glsl120) => "varying".to_owned(),
        (DeclKind::Varying, Stage::Vertex, ShaderTarget::Glsl330)
        | (DeclKind::Output, Stage::Fragment, ShaderTarget::Glsl330) => "out".to_owned(),
        // Invalid combinations are filtered by validation/use before emission.
        (DeclKind::Attribute, Stage::Fragment, _)
        | (DeclKind::Output, Stage::Fragment, ShaderTarget::Glsl120)
        | (DeclKind::Output, Stage::Vertex, _) => return None,
    };
    Some(format!(
        "{} {} {};",
        qualifier,
        emit_type(&decl.ty),
        decl.name
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Stage {
    Vertex,
    Fragment,
}

fn collect_idents_expr(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Ident(name, _) => out.push(name.clone()),
        Expr::Number(_, _) | Expr::Bool(_, _) => {}
        Expr::Unary { expr, .. } => collect_idents_expr(expr, out),
        Expr::Binary { left, right, .. } => {
            collect_idents_expr(left, out);
            collect_idents_expr(right, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_idents_expr(a, out);
            }
        }
        Expr::Member { object, .. } => collect_idents_expr(object, out),
        Expr::Paren(inner, _) => collect_idents_expr(inner, out),
    }
}
fn collect_idents_stmts(stmts: &[Stmt], out: &mut Vec<String>) {
    for s in stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    collect_idents_expr(v, out);
                }
            }
            Stmt::Assign { target, value, .. } => {
                collect_idents_expr(target, out);
                collect_idents_expr(value, out);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                collect_idents_expr(cond, out);
                collect_idents_stmts(then_body, out);
                collect_idents_stmts(else_body, out);
            }
            Stmt::Expr { expr, .. } => collect_idents_expr(expr, out),
            Stmt::Block { body, .. } => collect_idents_stmts(body, out),
        }
    }
}

fn decl_used_in_stage(decl: &Decl, stage: Stage, program: &ShaderDslProgram) -> bool {
    // Always include uniforms; include attributes in vertex; include varyings/outputs based on use.
    match decl.kind {
        DeclKind::Uniform => true,
        DeclKind::Attribute => matches!(stage, Stage::Vertex),
        DeclKind::Output => matches!(stage, Stage::Fragment),
        DeclKind::Varying => {
            let mut ids = Vec::new();
            match stage {
                Stage::Vertex => {
                    collect_idents_stmts(&program.vertex, &mut ids);
                    for f in &program.functions {
                        collect_idents_stmts(&f.body, &mut ids);
                    }
                }
                Stage::Fragment => {
                    collect_idents_stmts(&program.fragment, &mut ids);
                    for f in &program.functions {
                        collect_idents_stmts(&f.body, &mut ids);
                    }
                }
            }
            ids.iter().any(|n| n == &decl.name)
        }
    }
}

fn emit_stage(program: &ShaderDslProgram, stage: Stage, target: ShaderTarget) -> String {
    let mut out = String::new();
    out.push_str(target.version_directive());
    out.push('\n');
    // structs
    for s in &program.structs {
        out.push_str("struct ");
        out.push_str(&s.name);
        out.push_str(" {\n");
        for f in &s.fields {
            out.push_str("  ");
            out.push_str(&emit_type(&f.ty));
            out.push(' ');
            out.push_str(&f.name);
            out.push_str(";\n");
        }
        out.push_str("};\n");
    }
    // declarations
    for d in &program.decls {
        if !decl_used_in_stage(d, stage, program) {
            continue;
        }
        if let Some(line) = emit_decl(d, stage, target) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    // helper functions (all functions emitted for simplicity; deterministic)
    for f in &program.functions {
        let ret = f
            .return_type
            .as_ref()
            .map_or_else(|| "void".to_owned(), emit_type);
        out.push_str(&ret);
        out.push(' ');
        out.push_str(&f.name);
        out.push('(');
        for (i, p) in f.params.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&emit_type(&p.ty));
            out.push(' ');
            out.push_str(&p.name);
        }
        out.push_str(") {\n");
        for s in &f.body {
            emit_stmt(s, 1, &mut out);
        }
        out.push_str("}\n");
    }
    // main
    let body = match stage {
        Stage::Vertex => &program.vertex,
        Stage::Fragment => &program.fragment,
    };
    out.push_str("void main() {\n");
    for s in body {
        emit_stmt(s, 1, &mut out);
    }
    out.push_str("}\n");
    out
}
/// Compiled GLSL sources for one shader DSL program.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompiledShader {
    /// Program name if provided.
    pub name: Option<String>,
    /// Generated vertex GLSL.
    pub vertex: String,
    /// Generated fragment GLSL.
    pub fragment: String,
}

/// Parse and compile shader DSL source into GLSL 120/330.
pub fn compile(source: &str, target: ShaderTarget) -> Result<CompiledShader, ShaderDslError> {
    if source.trim().is_empty() {
        return Err(ShaderDslError::EmptySource);
    }
    if source.len() > MAX_DSL_SOURCE_BYTES {
        return Err(ShaderDslError::SourceTooLarge {
            limit: MAX_DSL_SOURCE_BYTES,
            actual: source.len(),
        });
    }
    let tokens = Lexer::new(source).lex()?;
    if tokens.len() > MAX_DSL_TOKENS {
        return Err(ShaderDslError::TooManyTokens {
            limit: MAX_DSL_TOKENS,
            actual: tokens.len(),
        });
    }
    let program = Parser::new(tokens).parse_program()?;
    validate_program(&program)?;
    Ok(CompiledShader {
        name: program.name.clone(),
        vertex: emit_stage(&program, Stage::Vertex, target),
        fragment: emit_stage(&program, Stage::Fragment, target),
    })
}

/// Convenience: compile to GLSL 120.
pub fn compile_glsl120(source: &str) -> Result<CompiledShader, ShaderDslError> {
    compile(source, ShaderTarget::Glsl120)
}
/// Convenience: compile to GLSL 330.
pub fn compile_glsl330(source: &str) -> Result<CompiledShader, ShaderDslError> {
    compile(source, ShaderTarget::Glsl330)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexer_always_appends_eof_token() {
        for source in ["", "   // trailing comment", "shader \"x\" { }"] {
            let tokens = Lexer::new(source).lex().expect("test input lexes");
            assert_eq!(
                tokens.last().map(|token| &token.kind),
                Some(&TokenKind::Eof),
                "source {source:?} must end with an EOF token"
            );
        }
    }

    #[test]
    fn compiles_minimal_program_to_120_and_330() {
        let src = r#"
            shader "demo" {
                uniform mat4 u_mvp;
                attribute vec3 a_pos;
                varying vec2 v_uv;
                vertex {
                    gl_Position = u_mvp * vec4(a_pos, 1.0);
                    v_uv = a_pos.xy;
                }
                fragment {
                    gl_FragColor = vec4(v_uv, 0.0, 1.0);
                }
            }
        "#;
        let gl120 = compile_glsl120(src).expect("120");
        assert_eq!(gl120.name.as_deref(), Some("demo"));
        assert!(gl120.vertex.contains("#version 120"));
        assert!(gl120.vertex.contains("attribute vec3 a_pos;"));
        assert!(gl120.vertex.contains("varying vec2 v_uv;"));
        assert!(gl120.fragment.contains("varying vec2 v_uv;"));
        assert!(gl120.fragment.contains("gl_FragColor"));

        let gl330 = compile_glsl330(src).expect("330");
        assert!(gl330.vertex.contains("#version 330 core"));
        assert!(gl330.vertex.contains("in vec3 a_pos;"));
        assert!(gl330.vertex.contains("out vec2 v_uv;"));
        assert!(gl330.fragment.contains("in vec2 v_uv;"));
    }

    #[test]
    fn supports_struct_and_function() {
        let src = r"
            struct Light { vec3 color; float intensity; };
            fn brighten(vec3 c, float k) -> vec3 { return c * k; }
            uniform vec3 u_color;
            output vec4 fragColor;
            vertex { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }
            fragment {
                let vec3 c = brighten(u_color, 2.0);
                fragColor = vec4(c, 1.0);
            }
        ";
        let out = compile_glsl330(src).expect("compile");
        assert!(out.fragment.contains("struct Light {"));
        assert!(out.fragment.contains("vec3 brighten(vec3 c, float k)"));
        assert!(out.fragment.contains("return (c * k);"));
        assert!(out.fragment.contains("vec3 c = brighten(u_color, 2.0);"));
        assert!(out.fragment.contains("out vec4 fragColor;"));
    }

    #[test]
    fn rejects_nan_unknown_type_and_duplicates_with_positions() {
        let nan = "vertex { let float x = NaN; }";
        let err = compile_glsl120(nan).unwrap_err();
        assert!(matches!(
            err,
            ShaderDslError::InvalidNumber { .. }
                | ShaderDslError::UnknownIdentifier { .. }
                | ShaderDslError::InvalidConstruct { .. }
        ));

        let unknown = "uniform nope x;";
        let err = compile_glsl120(unknown).unwrap_err();
        match err {
            ShaderDslError::UnknownType { span, name } => {
                assert_eq!(name, "nope");
                assert!(span.line >= 1);
            }
            other => panic!("unexpected: {other}"),
        }

        let dup = "uniform float a; uniform float a; vertex { gl_Position = vec4(a); } fragment { gl_FragColor = vec4(a); }";
        let err = compile_glsl120(dup).unwrap_err();
        assert!(matches!(err, ShaderDslError::DuplicateDeclaration { .. }));
    }

    #[test]
    fn enforces_limits_and_rejects_bad_syntax() {
        let big = "a".repeat(MAX_DSL_SOURCE_BYTES + 1);
        let err = compile_glsl120(&big).unwrap_err();
        assert!(matches!(err, ShaderDslError::SourceTooLarge { .. }));

        let bad = "vertex { if (true) { return; }"; // missing braces/paren close
        let err = compile_glsl120(bad).unwrap_err();
        assert!(matches!(
            err,
            ShaderDslError::UnexpectedEof { .. } | ShaderDslError::UnexpectedToken { .. }
        ));

        let deep = format!(
            "vertex {{ {} gl_Position = vec4(1.0); {} }}",
            "{".repeat(80),
            "}".repeat(80)
        );
        let err = compile_glsl120(&deep).unwrap_err();
        assert!(matches!(err, ShaderDslError::NestingTooDeep { .. }));
    }

    #[test]
    fn rejects_unknown_identifier_in_expression() {
        let err = compile_glsl120(
            "vertex { gl_Position = vec4(missing); } fragment { gl_FragColor = vec4(0.0); }",
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ShaderDslError::UnknownIdentifier { name, .. } if name == "missing"
        ));
    }

    #[test]
    fn rejects_duplicate_local_variable() {
        let err = compile_glsl120("vertex { let float x = 1.0; let float x = 2.0; gl_Position = vec4(x); } fragment { gl_FragColor = vec4(0.0); }")
            .unwrap_err();
        assert!(matches!(
            err,
            ShaderDslError::DuplicateDeclaration { name, .. } if name == "x"
        ));
    }

    #[test]
    fn allows_forward_struct_reference() {
        let src = "uniform Foo u; struct Foo { float x; } vertex { gl_Position = vec4(u.x); } fragment { gl_FragColor = vec4(u.x); }";
        compile_glsl120(src).expect("forward struct reference should compile");
    }

    #[test]
    fn enforces_if_branch_scope() {
        let err = compile_glsl120(
            "vertex { if (true) { let float x = 1.0; } gl_Position = vec4(x); } fragment { gl_FragColor = vec4(0.0); }",
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ShaderDslError::UnknownIdentifier { name, .. } if name == "x"
        ));
    }
}
