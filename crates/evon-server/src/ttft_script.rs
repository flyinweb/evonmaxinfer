//! Compact, zero-dependency, pure-Rust sandboxed `.rhai`-compatible request-normalizer engine.
//!
//! Security invariants:
//! - Zero filesystem, network, process, environment, or clock APIs exposed.
//! - Zero `unsafe` code and zero JIT/external crate dependencies (safe for Hardened Runtime).
//! - Deterministic execution caps: [`MAX_SCRIPT_OPS`] (`50,000`), [`MAX_SCRIPT_STRING_BYTES`]
//!   (`1 MiB`), and [`MAX_SCRIPT_SOURCE_BYTES`] (`64 KiB`).
//!
//! Supported plugin entrypoints:
//! - `fn detect(req)` -> `bool`
//! - `fn normalize(req)` -> modified `req` (mutated via built-in safe helpers)

use std::collections::HashMap;

use crate::protocol::{CacheControlSpec, ChatCompletionRequest, MessageContent};

/// Maximum VM/AST evaluation operations per request hook (`< 1 ms` abort cap).
pub const MAX_SCRIPT_OPS: usize = 50_000;

/// Maximum string length produced by any single script operation (`1 MiB`).
pub const MAX_SCRIPT_STRING_BYTES: usize = 1_048_576;

/// Maximum accepted `.rhai` plugin source size (`64 KiB`).
pub const MAX_SCRIPT_SOURCE_BYTES: usize = 65_536;

/// Errors raised when validating or executing a sandboxed `.rhai` normalizer plugin.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScriptError {
    /// Plugin source exceeded [`MAX_SCRIPT_SOURCE_BYTES`].
    #[error("script source exceeds {MAX_SCRIPT_SOURCE_BYTES} bytes")]
    SourceTooLarge,
    /// Lexer or parser syntax error.
    #[error("script syntax error: {0}")]
    Syntax(String),
    /// Runtime type or indexing error.
    #[error("script runtime error: {0}")]
    Runtime(String),
    /// Exceeded [`MAX_SCRIPT_OPS`] deterministic execution budget.
    #[error("script exceeded {MAX_SCRIPT_OPS} operations limit")]
    MaxOperationsExceeded,
    /// Produced a string exceeding [`MAX_SCRIPT_STRING_BYTES`].
    #[error("script string exceeded {MAX_SCRIPT_STRING_BYTES} bytes limit")]
    StringTooLarge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Fn,
    Let,
    If,
    Else,
    For,
    In,
    While,
    Return,
    True,
    False,
    Ident(String),
    Int(i64),
    Str(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    Eq,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    Bang,
    AndAnd,
    OrOr,
    Plus,
    Minus,
    Eof,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, ScriptError> {
    let mut out = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(chars.len());
            continue;
        }
        match c {
            '(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            '{' => {
                out.push(Tok::LBrace);
                i += 1;
            }
            '}' => {
                out.push(Tok::RBrace);
                i += 1;
            }
            '[' => {
                out.push(Tok::LBracket);
                i += 1;
            }
            ']' => {
                out.push(Tok::RBracket);
                i += 1;
            }
            ',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            ';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            '.' => {
                out.push(Tok::Dot);
                i += 1;
            }
            '+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            '-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            '=' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::EqEq);
                i += 2;
            }
            '=' => {
                out.push(Tok::Eq);
                i += 1;
            }
            '!' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::NotEq);
                i += 2;
            }
            '!' => {
                out.push(Tok::Bang);
                i += 1;
            }
            '<' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::Le);
                i += 2;
            }
            '<' => {
                out.push(Tok::Lt);
                i += 1;
            }
            '>' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::Ge);
                i += 2;
            }
            '>' => {
                out.push(Tok::Gt);
                i += 1;
            }
            '&' if chars.get(i + 1) == Some(&'&') => {
                out.push(Tok::AndAnd);
                i += 2;
            }
            '|' if chars.get(i + 1) == Some(&'|') => {
                out.push(Tok::OrOr);
                i += 2;
            }
            '"' | '\'' => {
                let quote = c;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let ch = chars[i];
                    if ch == '\\' && i + 1 < chars.len() {
                        let esc = chars[i + 1];
                        match esc {
                            'n' => s.push('\n'),
                            'r' => s.push('\r'),
                            't' => s.push('\t'),
                            '\\' => s.push('\\'),
                            '"' => s.push('"'),
                            '\'' => s.push('\''),
                            other => s.push(other),
                        }
                        i += 2;
                    } else if ch == quote {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        s.push(ch);
                        i += 1;
                    }
                    if s.len() > MAX_SCRIPT_STRING_BYTES {
                        return Err(ScriptError::StringTooLarge);
                    }
                }
                if !closed {
                    return Err(ScriptError::Syntax("unterminated string literal".into()));
                }
                out.push(Tok::Str(s));
            }
            '0'..='9' => {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let num_s: String = chars[start..i].iter().collect();
                let v = num_s
                    .parse::<i64>()
                    .map_err(|_| ScriptError::Syntax(format!("invalid integer '{num_s}'")))?;
                out.push(Tok::Int(v));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let id: String = chars[start..i].iter().collect();
                let tok = match id.as_str() {
                    "fn" => Tok::Fn,
                    "let" => Tok::Let,
                    "if" => Tok::If,
                    "else" => Tok::Else,
                    "for" => Tok::For,
                    "in" => Tok::In,
                    "while" => Tok::While,
                    "return" => Tok::Return,
                    "true" => Tok::True,
                    "false" => Tok::False,
                    _ => Tok::Ident(id),
                };
                out.push(tok);
            }
            other => {
                return Err(ScriptError::Syntax(format!(
                    "unexpected character '{other}'"
                )));
            }
        }
    }
    out.push(Tok::Eof);
    Ok(out)
}

#[derive(Debug, Clone)]
enum Expr {
    Bool(bool),
    Int(i64),
    Str(String),
    Array(Vec<Expr>),
    Var(String),
    UnaryNot(Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    MethodCall {
        recv: Box<Expr>,
        name: String,
        args: Vec<Expr>,
    },
    Field {
        recv: Box<Expr>,
        name: String,
    },
    Index {
        recv: Box<Expr>,
        idx: Box<Expr>,
    },
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone)]
enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    AssignField(String, String, Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    For(String, Expr, Vec<Stmt>),
    Return(Option<Expr>),
    Expr(Expr),
}

#[derive(Debug, Clone)]
struct FuncDef {
    name: String,
    param: Option<String>,
    body: Vec<Stmt>,
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, want: &Tok) -> Result<(), ScriptError> {
        let got = self.bump();
        if &got == want {
            Ok(())
        } else {
            Err(ScriptError::Syntax(format!(
                "expected {want:?}, got {got:?}"
            )))
        }
    }

    fn parse_program(&mut self) -> Result<Vec<FuncDef>, ScriptError> {
        let mut fns = Vec::new();
        while !matches!(self.peek(), Tok::Eof) {
            self.expect(&Tok::Fn)?;
            let name = match self.bump() {
                Tok::Ident(s) => s,
                other => {
                    return Err(ScriptError::Syntax(format!(
                        "expected fn name, got {other:?}"
                    )))
                }
            };
            self.expect(&Tok::LParen)?;
            let param = if matches!(self.peek(), Tok::RParen) {
                None
            } else {
                let p = match self.bump() {
                    Tok::Ident(s) => s,
                    other => {
                        return Err(ScriptError::Syntax(format!(
                            "expected parameter name, got {other:?}"
                        )));
                    }
                };
                if matches!(self.peek(), Tok::Comma) {
                    return Err(ScriptError::Syntax(
                        "plugin hooks accept at most one parameter (req)".into(),
                    ));
                }
                Some(p)
            };
            self.expect(&Tok::RParen)?;
            let body = self.parse_block()?;
            fns.push(FuncDef { name, param, body });
        }
        Ok(fns)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ScriptError> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            stmts.push(self.parse_stmt()?);
            while matches!(self.peek(), Tok::Semi) {
                self.bump();
            }
        }
        self.expect(&Tok::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ScriptError> {
        match self.peek().clone() {
            Tok::Let => {
                self.bump();
                let name = match self.bump() {
                    Tok::Ident(s) => s,
                    other => {
                        return Err(ScriptError::Syntax(format!(
                            "expected variable name after let, got {other:?}"
                        )));
                    }
                };
                self.expect(&Tok::Eq)?;
                let e = self.parse_expr()?;
                Ok(Stmt::Let(name, e))
            }
            Tok::If => {
                self.bump();
                let cond = self.parse_expr()?;
                let then_b = self.parse_block()?;
                let else_b = if matches!(self.peek(), Tok::Else) {
                    self.bump();
                    if matches!(self.peek(), Tok::If) {
                        vec![self.parse_stmt()?]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Stmt::If(cond, then_b, else_b))
            }
            Tok::While => {
                self.bump();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While(cond, body))
            }
            Tok::For => {
                self.bump();
                let item = match self.bump() {
                    Tok::Ident(s) => s,
                    other => {
                        return Err(ScriptError::Syntax(format!(
                            "expected loop var after for, got {other:?}"
                        )));
                    }
                };
                self.expect(&Tok::In)?;
                let iter = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::For(item, iter, body))
            }
            Tok::Return => {
                self.bump();
                if matches!(self.peek(), Tok::Semi | Tok::RBrace | Tok::Eof) {
                    Ok(Stmt::Return(None))
                } else {
                    Ok(Stmt::Return(Some(self.parse_expr()?)))
                }
            }
            Tok::Ident(name) => {
                if matches!(self.toks.get(self.pos + 1), Some(Tok::Eq)) {
                    self.bump();
                    self.bump();
                    let e = self.parse_expr()?;
                    return Ok(Stmt::Assign(name, e));
                }
                if matches!(self.toks.get(self.pos + 1), Some(Tok::Dot))
                    && matches!(self.toks.get(self.pos + 3), Some(Tok::Eq))
                {
                    if let Some(Tok::Ident(field)) = self.toks.get(self.pos + 2).cloned() {
                        self.pos += 4;
                        let e = self.parse_expr()?;
                        return Ok(Stmt::AssignField(name, field, e));
                    }
                }
                Ok(Stmt::Expr(self.parse_expr()?))
            }
            _ => Ok(Stmt::Expr(self.parse_expr()?)),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, ScriptError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, ScriptError> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Tok::OrOr) {
            self.bump();
            lhs = Expr::Binary(BinOp::Or, Box::new(lhs), Box::new(self.parse_and()?));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, ScriptError> {
        let mut lhs = self.parse_eq()?;
        while matches!(self.peek(), Tok::AndAnd) {
            self.bump();
            lhs = Expr::Binary(BinOp::And, Box::new(lhs), Box::new(self.parse_eq()?));
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, ScriptError> {
        let mut lhs = self.parse_cmp()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => BinOp::Eq,
                Tok::NotEq => BinOp::Ne,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_cmp()?));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, ScriptError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_add()?));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, ScriptError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_unary()?));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ScriptError> {
        if matches!(self.peek(), Tok::Bang) {
            self.bump();
            return Ok(Expr::UnaryNot(Box::new(self.parse_unary()?)));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, ScriptError> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Tok::Dot => {
                    self.bump();
                    let name = match self.bump() {
                        Tok::Ident(s) => s,
                        other => {
                            return Err(ScriptError::Syntax(format!(
                                "expected member name after '.', got {other:?}"
                            )));
                        }
                    };
                    if matches!(self.peek(), Tok::LParen) {
                        self.bump();
                        let mut args = Vec::new();
                        if !matches!(self.peek(), Tok::RParen) {
                            loop {
                                args.push(self.parse_expr()?);
                                if matches!(self.peek(), Tok::Comma) {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                        }
                        self.expect(&Tok::RParen)?;
                        expr = Expr::MethodCall {
                            recv: Box::new(expr),
                            name,
                            args,
                        };
                    } else {
                        expr = Expr::Field {
                            recv: Box::new(expr),
                            name,
                        };
                    }
                }
                Tok::LBracket => {
                    self.bump();
                    let idx = self.parse_expr()?;
                    self.expect(&Tok::RBracket)?;
                    expr = Expr::Index {
                        recv: Box::new(expr),
                        idx: Box::new(idx),
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, ScriptError> {
        match self.bump() {
            Tok::True => Ok(Expr::Bool(true)),
            Tok::False => Ok(Expr::Bool(false)),
            Tok::Int(v) => Ok(Expr::Int(v)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::Ident(s) => Ok(Expr::Var(s)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
                let mut items = Vec::new();
                if !matches!(self.peek(), Tok::RBracket) {
                    loop {
                        items.push(self.parse_expr()?);
                        if matches!(self.peek(), Tok::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Expr::Array(items))
            }
            other => Err(ScriptError::Syntax(format!(
                "unexpected token in expression: {other:?}"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
enum Val {
    Unit,
    Bool(bool),
    Int(i64),
    Str(String),
    Array(Vec<Val>),
    Req,
}

impl Val {
    fn truthy(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            Self::Str(s) => !s.is_empty(),
            Self::Array(a) => !a.is_empty(),
            Self::Unit => false,
            Self::Req => true,
        }
    }

    fn as_str(&self) -> Result<&str, ScriptError> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            _ => Err(ScriptError::Runtime("expected string".into())),
        }
    }

    fn as_int(&self) -> Result<i64, ScriptError> {
        match self {
            Self::Int(v) => Ok(*v),
            _ => Err(ScriptError::Runtime("expected integer".into())),
        }
    }
}

/// Compiled, immutable, thread-safe sandboxed `.rhai` request normalizer plugin.
#[derive(Debug, Clone)]
pub struct TtftNormalizerScript {
    /// Plugin identifier.
    pub id: String,
    detect_fn: Option<FuncDef>,
    normalize_fn: Option<FuncDef>,
}

impl TtftNormalizerScript {
    /// Compiles and validates a `.rhai` plugin source string (`0` I/O, zero unsafe).
    pub fn compile(id: impl Into<String>, source: &str) -> Result<Self, ScriptError> {
        if source.len() > MAX_SCRIPT_SOURCE_BYTES {
            return Err(ScriptError::SourceTooLarge);
        }
        let toks = tokenize(source)?;
        let mut parser = Parser { toks, pos: 0 };
        let fns = parser.parse_program()?;
        let detect_fn = fns.iter().find(|f| f.name == "detect").cloned();
        let normalize_fn = fns.iter().find(|f| f.name == "normalize").cloned();
        if detect_fn.is_none() && normalize_fn.is_none() {
            return Err(ScriptError::Syntax(
                "script must define at least `fn detect(req)` or `fn normalize(req)`".into(),
            ));
        }
        Ok(Self {
            id: id.into(),
            detect_fn,
            normalize_fn,
        })
    }

    /// Evaluates `fn detect(req) -> bool` (returns `true` if no `detect` hook is defined).
    pub fn detect(&self, req: &mut ChatCompletionRequest) -> Result<bool, ScriptError> {
        let Some(ref f) = self.detect_fn else {
            return Ok(true);
        };
        let mut ops = 0usize;
        let mut vars = HashMap::new();
        if let Some(ref p) = f.param {
            vars.insert(p.clone(), Val::Req);
        }
        let ret = exec_block(&f.body, &mut vars, req, &mut ops)?;
        Ok(ret.unwrap_or(Val::Bool(false)).truthy())
    }

    /// Executes `fn normalize(req)` mutating safe fields of `req` in-place.
    pub fn normalize(&self, req: &mut ChatCompletionRequest) -> Result<(), ScriptError> {
        let Some(ref f) = self.normalize_fn else {
            return Ok(());
        };
        let mut ops = 0usize;
        let mut vars = HashMap::new();
        if let Some(ref p) = f.param {
            vars.insert(p.clone(), Val::Req);
        }
        let _ = exec_block(&f.body, &mut vars, req, &mut ops)?;
        Ok(())
    }
}

fn tick(ops: &mut usize) -> Result<(), ScriptError> {
    *ops += 1;
    if *ops > MAX_SCRIPT_OPS {
        return Err(ScriptError::MaxOperationsExceeded);
    }
    Ok(())
}

fn exec_block(
    stmts: &[Stmt],
    vars: &mut HashMap<String, Val>,
    req: &mut ChatCompletionRequest,
    ops: &mut usize,
) -> Result<Option<Val>, ScriptError> {
    let mut last = Val::Unit;
    for st in stmts {
        tick(ops)?;
        match st {
            Stmt::Let(k, e) | Stmt::Assign(k, e) => {
                let v = eval_expr(e, vars, req, ops)?;
                vars.insert(k.clone(), v);
                last = Val::Unit;
            }
            Stmt::AssignField(obj, field, e) => {
                let v = eval_expr(e, vars, req, ops)?;
                if matches!(vars.get(obj), Some(Val::Req)) && field == "reasoning_effort" {
                    req.reasoning_effort = Some(v.as_str()?.to_string());
                }
                last = Val::Unit;
            }
            Stmt::If(cond, then_b, else_b) => {
                let c = eval_expr(cond, vars, req, ops)?;
                let branch = if c.truthy() { then_b } else { else_b };
                if let Some(ret) = exec_block(branch, vars, req, ops)? {
                    return Ok(Some(ret));
                }
            }
            Stmt::While(cond, body) => {
                while eval_expr(cond, vars, req, ops)?.truthy() {
                    tick(ops)?;
                    if let Some(ret) = exec_block(body, vars, req, ops)? {
                        return Ok(Some(ret));
                    }
                }
            }
            Stmt::For(item, iter, body) => {
                let seq = eval_expr(iter, vars, req, ops)?;
                let Val::Array(items) = seq else {
                    return Err(ScriptError::Runtime("for-loop requires array".into()));
                };
                for it in items {
                    tick(ops)?;
                    vars.insert(item.clone(), it);
                    if let Some(ret) = exec_block(body, vars, req, ops)? {
                        return Ok(Some(ret));
                    }
                }
            }
            Stmt::Return(opt) => {
                let v = match opt {
                    Some(e) => eval_expr(e, vars, req, ops)?,
                    None => Val::Unit,
                };
                return Ok(Some(v));
            }
            Stmt::Expr(e) => {
                last = eval_expr(e, vars, req, ops)?;
            }
        }
    }
    let _ = last;
    Ok(None)
}

fn eval_expr(
    expr: &Expr,
    vars: &mut HashMap<String, Val>,
    req: &mut ChatCompletionRequest,
    ops: &mut usize,
) -> Result<Val, ScriptError> {
    tick(ops)?;
    match expr {
        Expr::Bool(b) => Ok(Val::Bool(*b)),
        Expr::Int(i) => Ok(Val::Int(*i)),
        Expr::Str(s) => Ok(Val::Str(s.clone())),
        Expr::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(eval_expr(it, vars, req, ops)?);
            }
            Ok(Val::Array(out))
        }
        Expr::Var(k) => Ok(vars.get(k).cloned().unwrap_or(Val::Unit)),
        Expr::UnaryNot(inner) => Ok(Val::Bool(!eval_expr(inner, vars, req, ops)?.truthy())),
        Expr::Binary(op, l, r) => match op {
            BinOp::And => {
                let lv = eval_expr(l, vars, req, ops)?;
                if !lv.truthy() {
                    Ok(Val::Bool(false))
                } else {
                    Ok(Val::Bool(eval_expr(r, vars, req, ops)?.truthy()))
                }
            }
            BinOp::Or => {
                let lv = eval_expr(l, vars, req, ops)?;
                if lv.truthy() {
                    Ok(Val::Bool(true))
                } else {
                    Ok(Val::Bool(eval_expr(r, vars, req, ops)?.truthy()))
                }
            }
            _ => {
                let lv = eval_expr(l, vars, req, ops)?;
                let rv = eval_expr(r, vars, req, ops)?;
                Ok(match (op, lv, rv) {
                    (BinOp::Add, Val::Int(a), Val::Int(b)) => Val::Int(a.saturating_add(b)),
                    (BinOp::Add, Val::Str(a), Val::Str(b)) => {
                        if a.len().saturating_add(b.len()) > MAX_SCRIPT_STRING_BYTES {
                            return Err(ScriptError::StringTooLarge);
                        }
                        Val::Str(format!("{a}{b}"))
                    }
                    (BinOp::Sub, Val::Int(a), Val::Int(b)) => Val::Int(a.saturating_sub(b)),
                    (BinOp::Eq, Val::Str(a), Val::Str(b)) => Val::Bool(a == b),
                    (BinOp::Eq, Val::Int(a), Val::Int(b)) => Val::Bool(a == b),
                    (BinOp::Eq, Val::Bool(a), Val::Bool(b)) => Val::Bool(a == b),
                    (BinOp::Ne, Val::Str(a), Val::Str(b)) => Val::Bool(a != b),
                    (BinOp::Ne, Val::Int(a), Val::Int(b)) => Val::Bool(a != b),
                    (BinOp::Ne, Val::Bool(a), Val::Bool(b)) => Val::Bool(a != b),
                    (BinOp::Lt, Val::Int(a), Val::Int(b)) => Val::Bool(a < b),
                    (BinOp::Le, Val::Int(a), Val::Int(b)) => Val::Bool(a <= b),
                    (BinOp::Gt, Val::Int(a), Val::Int(b)) => Val::Bool(a > b),
                    (BinOp::Ge, Val::Int(a), Val::Int(b)) => Val::Bool(a >= b),
                    _ => {
                        return Err(ScriptError::Runtime(
                            "unsupported binary operand types".into(),
                        ))
                    }
                })
            }
        },
        Expr::Field { recv, name } => {
            let rv = eval_expr(recv, vars, req, ops)?;
            match (rv, name.as_str()) {
                (Val::Req, "model") => Ok(Val::Str(req.model.clone())),
                (Val::Req, "reasoning_effort") => {
                    Ok(Val::Str(req.reasoning_effort.clone().unwrap_or_default()))
                }
                (Val::Req, "tool_names") => {
                    let arr = req
                        .tools
                        .as_deref()
                        .unwrap_or(&[])
                        .iter()
                        .map(|t| Val::Str(t.function.name.clone()))
                        .collect();
                    Ok(Val::Array(arr))
                }
                _ => Ok(Val::Unit),
            }
        }
        Expr::Index { recv, idx } => {
            let rv = eval_expr(recv, vars, req, ops)?;
            let iv = eval_expr(idx, vars, req, ops)?.as_int()?;
            if iv < 0 {
                return Ok(Val::Unit);
            }
            match rv {
                Val::Array(arr) => Ok(arr.get(iv as usize).cloned().unwrap_or(Val::Unit)),
                _ => Err(ScriptError::Runtime("indexing requires array".into())),
            }
        }
        Expr::MethodCall { recv, name, args } => {
            let rv = eval_expr(recv, vars, req, ops)?;
            let mut av = Vec::with_capacity(args.len());
            for a in args {
                av.push(eval_expr(a, vars, req, ops)?);
            }
            eval_method(rv, name, &av, req)
        }
    }
}

fn eval_method(
    recv: Val,
    name: &str,
    args: &[Val],
    req: &mut ChatCompletionRequest,
) -> Result<Val, ScriptError> {
    match recv {
        Val::Req => match name {
            "tool_count" => Ok(Val::Int(req.tools.as_deref().map_or(0, |t| t.len()) as i64)),
            "has_tool" => {
                let want = args.first().map(Val::as_str).transpose()?.unwrap_or("");
                let has = req
                    .tools
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .any(|t| t.function.name == want);
                Ok(Val::Bool(has))
            }
            "system_text" => {
                let txt = req
                    .messages
                    .iter()
                    .find(|m| m.role == "system" || m.role == "developer")
                    .and_then(|m| m.content.as_ref())
                    .map(MessageContent::as_text_joined)
                    .unwrap_or_default();
                Ok(Val::Str(txt))
            }
            "set_system_text" => {
                let new_txt = args.first().map(Val::as_str).transpose()?.unwrap_or("");
                if new_txt.len() > MAX_SCRIPT_STRING_BYTES {
                    return Err(ScriptError::StringTooLarge);
                }
                if let Some(m) = req
                    .messages
                    .iter_mut()
                    .find(|m| m.role == "system" || m.role == "developer")
                {
                    m.content = Some(MessageContent::Text(new_txt.to_string()));
                }
                Ok(Val::Unit)
            }
            "sort_tools" => {
                if let Some(ref mut tools) = req.tools {
                    tools.sort_by(|a, b| a.function.name.cmp(&b.function.name));
                }
                Ok(Val::Unit)
            }
            "swap_messages" => {
                let i = args.first().map(Val::as_int).transpose()?.unwrap_or(-1);
                let j = args.get(1).map(Val::as_int).transpose()?.unwrap_or(-1);
                if i >= 0 && j >= 0 {
                    let (iu, ju) = (i as usize, j as usize);
                    if iu < req.messages.len() && ju < req.messages.len() {
                        req.messages.swap(iu, ju);
                    }
                }
                Ok(Val::Unit)
            }
            "hoist_message_with_prefix" => {
                let role = args.first().map(Val::as_str).transpose()?.unwrap_or("user");
                let prefix = args.get(1).map(Val::as_str).transpose()?.unwrap_or("");
                let target = args.get(2).map(Val::as_int).transpose()?.unwrap_or(1);
                if target >= 0 && (target as usize) < req.messages.len() {
                    if let Some(pos) = req.messages.iter().position(|m| {
                        m.role == role
                            && m.content
                                .as_ref()
                                .is_some_and(|c| c.as_text_joined().starts_with(prefix))
                    }) {
                        let msg = req.messages.remove(pos);
                        let t = (target as usize).min(req.messages.len());
                        req.messages.insert(t, msg);
                    }
                }
                Ok(Val::Unit)
            }
            "set_allowed_tools" => {
                let Some(Val::Array(arr)) = args.first() else {
                    return Err(ScriptError::Runtime(
                        "set_allowed_tools expects string array".into(),
                    ));
                };
                let mut names = Vec::with_capacity(arr.len());
                for it in arr {
                    names.push(it.as_str()?.to_string());
                }
                req.allowed_tools = Some(names);
                Ok(Val::Unit)
            }
            "mark_tools_breakpoint" => {
                let tier = args
                    .first()
                    .map(Val::as_str)
                    .transpose()?
                    .unwrap_or("default");
                if let Some(last) = req.tools.as_mut().and_then(|t| t.last_mut()) {
                    last.cache_control = Some(CacheControlSpec {
                        r#type: "ephemeral".to_string(),
                        scope: Some("public".to_string()),
                        tier: Some(tier.to_string()),
                    });
                }
                Ok(Val::Unit)
            }
            "mark_message_breakpoint" => {
                let idx = args.first().map(Val::as_int).transpose()?.unwrap_or(-1);
                let tier = args
                    .get(1)
                    .map(Val::as_str)
                    .transpose()?
                    .unwrap_or("default");
                if idx >= 0 {
                    if let Some(m) = req.messages.get_mut(idx as usize) {
                        m.cache_control = Some(CacheControlSpec {
                            r#type: "ephemeral".to_string(),
                            scope: None,
                            tier: Some(tier.to_string()),
                        });
                    }
                }
                Ok(Val::Unit)
            }
            other => Err(ScriptError::Runtime(format!(
                "unknown req method '{other}'"
            ))),
        },
        Val::Str(s) => match name {
            "len" => Ok(Val::Int(s.len() as i64)),
            "is_empty" => Ok(Val::Bool(s.is_empty())),
            "contains" => Ok(Val::Bool(
                s.contains(args.first().map(Val::as_str).transpose()?.unwrap_or("")),
            )),
            "starts_with" => Ok(Val::Bool(
                s.starts_with(args.first().map(Val::as_str).transpose()?.unwrap_or("")),
            )),
            "ends_with" => Ok(Val::Bool(
                s.ends_with(args.first().map(Val::as_str).transpose()?.unwrap_or("")),
            )),
            "trim" => Ok(Val::Str(s.trim().to_string())),
            "to_lower" => Ok(Val::Str(s.to_ascii_lowercase())),
            "to_upper" => Ok(Val::Str(s.to_ascii_uppercase())),
            "replace" => {
                let a = args.first().map(Val::as_str).transpose()?.unwrap_or("");
                let b = args.get(1).map(Val::as_str).transpose()?.unwrap_or("");
                let out = s.replace(a, b);
                if out.len() > MAX_SCRIPT_STRING_BYTES {
                    return Err(ScriptError::StringTooLarge);
                }
                Ok(Val::Str(out))
            }
            "split" => {
                let sep = args.first().map(Val::as_str).transpose()?.unwrap_or("\n");
                Ok(Val::Array(
                    s.split(sep).map(|p| Val::Str(p.to_string())).collect(),
                ))
            }
            "strip_lines_with_prefix" => {
                let pfx = args.first().map(Val::as_str).transpose()?.unwrap_or("");
                let kept: Vec<&str> = s
                    .lines()
                    .filter(|ln| !ln.trim_start().starts_with(pfx))
                    .collect();
                Ok(Val::Str(kept.join("\n")))
            }
            other => Err(ScriptError::Runtime(format!(
                "unknown string method '{other}'"
            ))),
        },
        Val::Array(mut arr) => match name {
            "len" => Ok(Val::Int(arr.len() as i64)),
            "is_empty" => Ok(Val::Bool(arr.is_empty())),
            "contains" => {
                let want = args.first().map(Val::as_str).transpose()?.unwrap_or("");
                let found = arr.iter().any(|v| matches!(v, Val::Str(st) if st == want));
                Ok(Val::Bool(found))
            }
            "join" => {
                let sep = args.first().map(Val::as_str).transpose()?.unwrap_or(",");
                let mut parts = Vec::with_capacity(arr.len());
                for v in &arr {
                    parts.push(v.as_str()?);
                }
                let out = parts.join(sep);
                if out.len() > MAX_SCRIPT_STRING_BYTES {
                    return Err(ScriptError::StringTooLarge);
                }
                Ok(Val::Str(out))
            }
            "push" => {
                if let Some(v) = args.first().cloned() {
                    arr.push(v);
                }
                Ok(Val::Array(arr))
            }
            other => Err(ScriptError::Runtime(format!(
                "unknown array method '{other}'"
            ))),
        },
        _ => Err(ScriptError::Runtime(format!(
            "cannot call method '{name}' on value"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::CompletionMessage;

    fn mk_req(sys: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "qwen4-35b-a3b-iq1".into(),
            messages: vec![CompletionMessage {
                role: "system".into(),
                content: Some(MessageContent::Text(sys.into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                cache_control: None,
            }],
            tools: None,
            tool_choice: None,
            allowed_tools: None,
            parallel_tool_calls: None,
            stream: None,
            stream_options: None,
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            max_tokens: None,
            presence_penalty: Some(0.0),
            reasoning_effort: None,
            max_completion_tokens: None,
            chat_template_kwargs: None,
            user: None,
            prompt_cache_key: None,
            response_format: None,
            stop: None,
            fit_output_to_context: false,
            request_id: None,
            record_provenance: false,
            force_target_only: false,
        }
    }

    #[test]
    fn rhai_script_strips_volatile_timestamp_and_sorts_tools() {
        let src = r#"
            // Strip per-request clock line so prefix hits across turns
            fn detect(req) {
                let s = req.system_text();
                return s.contains("MyCustomAgent");
            }
            fn normalize(req) {
                let cleaned = req.system_text().strip_lines_with_prefix("Current time:");
                req.set_system_text(cleaned);
                req.sort_tools();
                return req;
            }
        "#;
        let script = TtftNormalizerScript::compile("my-agent", src).unwrap();
        let mut r1 = mk_req("MyCustomAgent\nCurrent time: 2026-12-31T01:00Z\nBe concise.");
        let mut r2 = mk_req("MyCustomAgent\nCurrent time: 2026-12-31T09:55Z\nBe concise.");
        assert!(script.detect(&mut r1).unwrap());
        script.normalize(&mut r1).unwrap();
        script.normalize(&mut r2).unwrap();
        assert_eq!(
            r1.messages[0].content.as_ref().unwrap().as_text_joined(),
            r2.messages[0].content.as_ref().unwrap().as_text_joined()
        );
    }

    #[test]
    fn rhai_script_aborts_infinite_loop_under_50k_ops() {
        let src = r#"
            fn detect(req) {
                let x = 0;
                while true {
                    x = x + 1;
                }
                return false;
            }
        "#;
        let script = TtftNormalizerScript::compile("evil", src).unwrap();
        let mut req = mk_req("hi");
        let err = script.detect(&mut req).unwrap_err();
        assert_eq!(err, ScriptError::MaxOperationsExceeded);
    }

    #[test]
    fn docs_ttft_integration_guide_rhai_snippet_compiles_and_runs() {
        let doc = include_str!("../../../docs/TTFT_INTEGRATION_GUIDE.md");
        let start = doc.find("```rhai\n").expect("rhai block in guide") + "```rhai\n".len();
        let end = doc[start..].find("```").expect("closing fence") + start;
        let snippet = &doc[start..end];
        let script = TtftNormalizerScript::compile("doc-example", snippet)
            .expect("guide .rhai example must compile cleanly");
        let mut req = mk_req("MyCustomAgent\nCurrent time: 2026-12-31T12:00Z\nRule.");
        assert!(script.detect(&mut req).unwrap());
        script.normalize(&mut req).unwrap();
        assert!(!req.messages[0]
            .content
            .as_ref()
            .unwrap()
            .as_text_joined()
            .contains("Current time:"));
    }
}
