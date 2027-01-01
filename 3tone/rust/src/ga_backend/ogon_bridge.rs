//! Deterministic bridge between the GA backend SSA IR and OGON documents.
//!
//! # Mapping contract
//!
//! `Module` is represented by a single `@Module` node (`id = "module"`),
//! `@Function` nodes (`fn_<index>`), `@Inst` nodes (`fn_<fn>_inst_<inst>`),
//! `@Signature` nodes (`sig_<index>`) and `@GaType` nodes
//! (`gatype_<index>`). Canonical English mnemonics are stored as the `op`
//! attribute; canonical English identifiers are stable wire names.
//!
//! Hyperedges:
//! - `contains`: `@Module` -> `@Function` (target port = function index);
//! - `has_signature`: `@GaType` -> `@Signature`;
//! - `has_type`: `@Inst` -> `@GaType` for GA instructions;
//! - `param`: `@Module` -> `@Function` (target port = parameter index,
//!   attribute `value` = SSA value id);
//! - `ssa_use`: SSA def-use hyperedge with one source per operand endpoint
//!   (defining `@Inst` or parameter port of `@Function`) and one target
//!   `@Inst` endpoint;
//! - `ret`: defining node -> `@Function` (attribute `value` = return value id).
//!
//! Nodes and attributes are emitted in deterministic canonical order. The
//! importer accepts nodes/edges in any document order but requires canonical
//! identifiers, contiguous indices, complete/consistent relationships, valid
//! attributes and a valid resulting [`Module`]. Any failure returns a typed
//! [`OgonBridgeError`] without partial output.

use crate::ga_backend::ir::{
    BladeMask, Function, GaType, Inst, IrError, Module, Signature, Value, MAX_FUNCTIONS,
    MAX_INSTS_PER_FUNCTION, MAX_PARAMS,
};
use crate::ga_backend_aliases::{localize_quantity, resolve_term, BackendLocale, TermId, TermKind};
use crate::ogon::{
    OgonDocument, OgonEdge, OgonEndpoint, OgonError, OgonGraph, OgonMetadata, OgonNode, OgonRole,
    OgonValue, OGON_VERSION,
};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

/// Stable format marker stored in OGON document metadata.
pub const BRIDGE_FORMAT: &str = "3tone-ga-ir";
/// Schema version stored in OGON document metadata.
pub const BRIDGE_SCHEMA_VERSION: &str = "1";
/// Maximum number of nodes emitted by the bridge (matches OGON defaults).
pub const MAX_BRIDGE_NODES: usize = 100_000;
/// Maximum number of edges emitted by the bridge (matches OGON defaults).
pub const MAX_BRIDGE_EDGES: usize = 100_000;

const MODULE_NODE_ID: &str = "module";
const MODULE_TYPE: &str = "Module";
const FUNCTION_TYPE: &str = "Function";
const INST_TYPE: &str = "Inst";
const SIGNATURE_TYPE: &str = "Signature";
const GATYPE_TYPE: &str = "GaType";

const EDGE_CONTAINS: &str = "contains";
const EDGE_HAS_SIGNATURE: &str = "has_signature";
const EDGE_HAS_TYPE: &str = "has_type";
const EDGE_PARAM: &str = "param";
const EDGE_SSA_USE: &str = "ssa_use";
const EDGE_RET: &str = "ret";

/// Typed error returned by the OGON bridge.
#[derive(Clone, Debug, PartialEq)]
pub enum OgonBridgeError {
    /// Input IR failed validation.
    Ir(IrError),
    /// OGON parsing, serialization or graph operation failed.
    Ogon(OgonError),
    /// The document does not follow the bridge schema.
    UnsupportedDocument {
        /// Human-readable reason.
        message: String,
    },
    /// A node id appears more than once.
    DuplicateNode {
        /// Duplicated node id.
        id: String,
    },
    /// A required top-level node type is absent.
    MissingNode {
        /// Missing node type.
        expected_type: &'static str,
    },
    /// A node is malformed.
    InvalidNode {
        /// Node id.
        id: String,
        /// Human-readable reason.
        message: String,
    },
    /// A node attribute is missing, has the wrong type or an unknown key.
    InvalidAttribute {
        /// Node id.
        node: String,
        /// Attribute key.
        key: String,
        /// Human-readable reason.
        message: String,
    },
    /// A hyperedge is malformed or inconsistent.
    InvalidEdge {
        /// Zero-based edge index in the source graph.
        index: usize,
        /// Human-readable reason.
        message: String,
    },
    /// A floating-point attribute is not finite or not exactly representable
    /// as `f32`.
    InvalidFloat {
        /// Node id.
        node: String,
        /// Attribute key.
        key: String,
    },
    /// A bridge resource limit was exceeded.
    LimitExceeded {
        /// Name of the limited quantity.
        what: &'static str,
        /// Observed value.
        value: usize,
        /// Maximum allowed value.
        max: usize,
    },
}

impl OgonBridgeError {
    /// Stable canonical English variant key.
    #[must_use]
    pub const fn variant_key(&self) -> &'static str {
        match self {
            Self::Ir(_) => "Ir",
            Self::Ogon(_) => "Ogon",
            Self::UnsupportedDocument { .. } => "UnsupportedDocument",
            Self::DuplicateNode { .. } => "DuplicateNode",
            Self::MissingNode { .. } => "MissingNode",
            Self::InvalidNode { .. } => "InvalidNode",
            Self::InvalidAttribute { .. } => "InvalidAttribute",
            Self::InvalidEdge { .. } => "InvalidEdge",
            Self::InvalidFloat { .. } => "InvalidFloat",
            Self::LimitExceeded { .. } => "LimitExceeded",
        }
    }

    /// Render this error in the selected locale (Russian by default).
    #[must_use]
    pub fn localized(&self, locale: BackendLocale) -> String {
        match (locale, self) {
            (BackendLocale::Ru, Self::Ir(e)) => format!("ошибка IR: {}", e.localized(locale)),
            (BackendLocale::En, Self::Ir(e)) => format!("IR error: {}", e.localized(locale)),
            (BackendLocale::Ru, Self::Ogon(e)) => format!("ошибка OGON: {e}"),
            (BackendLocale::En, Self::Ogon(e)) => format!("OGON error: {e}"),
            (BackendLocale::Ru, Self::UnsupportedDocument { message }) => {
                format!("неподдерживаемый документ OGON: {message}")
            }
            (BackendLocale::En, Self::UnsupportedDocument { message }) => {
                format!("unsupported OGON document: {message}")
            }
            (BackendLocale::Ru, Self::DuplicateNode { id }) => {
                format!("дублирующийся идентификатор узла {id:?}")
            }
            (BackendLocale::En, Self::DuplicateNode { id }) => {
                format!("duplicate node id {id:?}")
            }
            (BackendLocale::Ru, Self::MissingNode { expected_type }) => {
                format!("отсутствует обязательный узел @{expected_type}")
            }
            (BackendLocale::En, Self::MissingNode { expected_type }) => {
                format!("missing required node @{expected_type}")
            }
            (BackendLocale::Ru, Self::InvalidNode { id, message }) => {
                format!("недопустимый узел {id:?}: {message}")
            }
            (BackendLocale::En, Self::InvalidNode { id, message }) => {
                format!("invalid node {id:?}: {message}")
            }
            (BackendLocale::Ru, Self::InvalidAttribute { node, key, message }) => {
                format!("недопустимый атрибут {key:?} узла {node:?}: {message}")
            }
            (BackendLocale::En, Self::InvalidAttribute { node, key, message }) => {
                format!("invalid attribute {key:?} on node {node:?}: {message}")
            }
            (BackendLocale::Ru, Self::InvalidEdge { index, message }) => {
                format!("недопустимое гиперребро #{index}: {message}")
            }
            (BackendLocale::En, Self::InvalidEdge { index, message }) => {
                format!("invalid hyperedge #{index}: {message}")
            }
            (BackendLocale::Ru, Self::InvalidFloat { node, key }) => {
                format!("недопустимое значение float в {key:?} узла {node:?}")
            }
            (BackendLocale::En, Self::InvalidFloat { node, key }) => {
                format!("invalid float value in {key:?} of node {node:?}")
            }
            (BackendLocale::Ru, Self::LimitExceeded { what, value, max }) => format!(
                "{} равно {value}, но предел равен {max}",
                localize_quantity(what, BackendLocale::Ru)
            ),
            (BackendLocale::En, Self::LimitExceeded { what, value, max }) => {
                format!("{what} is {value} but limit is {max}")
            }
        }
    }
}

impl fmt::Display for OgonBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.localized(BackendLocale::Ru))
    }
}

impl Error for OgonBridgeError {}

impl From<IrError> for OgonBridgeError {
    fn from(value: IrError) -> Self {
        Self::Ir(value)
    }
}

impl From<OgonError> for OgonBridgeError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

fn limit_error(what: &'static str, value: usize, max: usize) -> OgonBridgeError {
    OgonBridgeError::LimitExceeded { what, value, max }
}

fn attr_error(node: &str, key: &str, message: impl Into<String>) -> OgonBridgeError {
    OgonBridgeError::InvalidAttribute {
        node: node.to_string(),
        key: key.to_string(),
        message: message.into(),
    }
}

fn node_error(id: &str, message: impl Into<String>) -> OgonBridgeError {
    OgonBridgeError::InvalidNode {
        id: id.to_string(),
        message: message.into(),
    }
}

fn edge_error(index: usize, message: impl Into<String>) -> OgonBridgeError {
    OgonBridgeError::InvalidEdge {
        index,
        message: message.into(),
    }
}

fn checked_to_i64(value: usize, what: &'static str) -> Result<i64, OgonBridgeError> {
    i64::try_from(value).map_err(|_| limit_error(what, value, i64::MAX as usize))
}

fn checked_to_u32(value: usize, what: &'static str) -> Result<u32, OgonBridgeError> {
    u32::try_from(value).map_err(|_| limit_error(what, value, u32::MAX as usize))
}

fn checked_add_count(
    total: &mut usize,
    add: usize,
    what: &'static str,
    max: usize,
) -> Result<(), OgonBridgeError> {
    let next = total.checked_add(add).ok_or_else(|| {
        let observed = total.saturating_add(add);
        limit_error(what, observed, max)
    })?;
    if next > max {
        return Err(limit_error(what, next, max));
    }
    *total = next;
    Ok(())
}

// ---------------------------------------------------------------------------
// IR -> OGON document
// ---------------------------------------------------------------------------

fn collect_types(module: &Module) -> (Vec<Signature>, Vec<GaType>) {
    let mut sig_keys: BTreeSet<(u8, u8, u8)> = BTreeSet::new();
    let mut type_keys: BTreeSet<(u8, u8, u8, u64)> = BTreeSet::new();
    for func in &module.functions {
        for inst in &func.insts {
            match inst {
                Inst::GeomMul { ty, .. }
                | Inst::Sandwich { ty, .. }
                | Inst::Exp { ty, .. }
                | Inst::GaAdd { ty, .. }
                | Inst::GaSub { ty, .. }
                | Inst::GaScale { ty, .. }
                | Inst::Reverse { ty, .. }
                | Inst::GradeProject { ty, .. }
                | Inst::Wedge { ty, .. }
                | Inst::LeftContraction { ty, .. } => {
                    sig_keys.insert((ty.sig.p(), ty.sig.q(), ty.sig.r()));
                    type_keys.insert((ty.sig.p(), ty.sig.q(), ty.sig.r(), ty.mask.bits()));
                }
                _ => {}
            }
        }
    }
    let mut signatures = Vec::new();
    for (p, q, r) in &sig_keys {
        if let Ok(sig) = Signature::new(*p, *q, *r) {
            signatures.push(sig);
        }
    }
    let mut gatypes = Vec::new();
    for (p, q, r) in &sig_keys {
        if let Ok(sig) = Signature::new(*p, *q, *r) {
            for (tp, tq, tr, mask) in &type_keys {
                if (tp, tq, tr) == (p, q, r) {
                    gatypes.push(GaType {
                        sig,
                        mask: BladeMask::new(*mask),
                    });
                }
            }
        }
    }
    (signatures, gatypes)
}

fn estimate_bridge_size(module: &Module) -> Result<(usize, usize), OgonBridgeError> {
    let mut node_count = 1usize;
    let mut edge_count = 0usize;
    checked_add_count(
        &mut node_count,
        module.functions.len(),
        "bridge node count",
        MAX_BRIDGE_NODES,
    )?;
    checked_add_count(
        &mut edge_count,
        module.functions.len(),
        "bridge edge count",
        MAX_BRIDGE_EDGES,
    )?;
    let (signatures, gatypes) = collect_types(module);
    checked_add_count(
        &mut node_count,
        signatures.len(),
        "bridge node count",
        MAX_BRIDGE_NODES,
    )?;
    checked_add_count(
        &mut node_count,
        gatypes.len(),
        "bridge node count",
        MAX_BRIDGE_NODES,
    )?;
    checked_add_count(
        &mut edge_count,
        gatypes.len(),
        "bridge edge count",
        MAX_BRIDGE_EDGES,
    )?;
    for func in &module.functions {
        checked_add_count(
            &mut node_count,
            func.insts.len(),
            "bridge node count",
            MAX_BRIDGE_NODES,
        )?;
        checked_add_count(
            &mut edge_count,
            func.params.len(),
            "bridge edge count",
            MAX_BRIDGE_EDGES,
        )?;
        if func.ret.is_some() {
            checked_add_count(&mut edge_count, 1, "bridge edge count", MAX_BRIDGE_EDGES)?;
        }
        for inst in &func.insts {
            if inst.is_ga() {
                checked_add_count(&mut edge_count, 1, "bridge edge count", MAX_BRIDGE_EDGES)?;
            }
            if !inst.referenced_values().is_empty() {
                checked_add_count(&mut edge_count, 1, "bridge edge count", MAX_BRIDGE_EDGES)?;
            }
        }
    }
    Ok((node_count, edge_count))
}

fn add_node(graph: &mut OgonGraph, node: OgonNode) -> Result<(), OgonBridgeError> {
    graph.add_node(node)?;
    Ok(())
}

fn add_edge(graph: &mut OgonGraph, edge: OgonEdge) -> Result<(), OgonBridgeError> {
    graph.add_edge(edge)?;
    Ok(())
}

fn endpoint(node_id: &str, port: u32, role: OgonRole) -> OgonEndpoint {
    OgonEndpoint::new(node_id, port, role)
}

fn int_value(value: usize, what: &'static str) -> Result<OgonValue, OgonBridgeError> {
    Ok(OgonValue::Int(checked_to_i64(value, what)?))
}

fn push_module_node(graph: &mut OgonGraph, module: &Module) -> Result<(), OgonBridgeError> {
    let node = OgonNode::new(MODULE_TYPE, MODULE_NODE_ID).with_attribute(
        "function_count",
        int_value(module.functions.len(), "function count")?,
    );
    add_node(graph, node)
}

fn push_signature_nodes(
    graph: &mut OgonGraph,
    signatures: &[Signature],
) -> Result<(), OgonBridgeError> {
    for (index, sig) in signatures.iter().enumerate() {
        let node = OgonNode::new(SIGNATURE_TYPE, format!("sig_{index}"))
            .with_attribute("index", int_value(index, "signature index")?)
            .with_attribute("p", OgonValue::Int(i64::from(sig.p())))
            .with_attribute("q", OgonValue::Int(i64::from(sig.q())))
            .with_attribute("r", OgonValue::Int(i64::from(sig.r())))
            .with_attribute("dimension", OgonValue::Int(i64::from(sig.dimension())));
        add_node(graph, node)?;
    }
    Ok(())
}

fn push_gatype_nodes(graph: &mut OgonGraph, gatypes: &[GaType]) -> Result<(), OgonBridgeError> {
    for (index, ty) in gatypes.iter().enumerate() {
        let node = OgonNode::new(GATYPE_TYPE, format!("gatype_{index}"))
            .with_attribute("index", int_value(index, "ga type index")?)
            .with_attribute(
                "mask",
                OgonValue::String(format!("0x{:016x}", ty.mask.bits())),
            );
        add_node(graph, node)?;
    }
    Ok(())
}

fn ga_type_index(gatypes: &[GaType], ty: &GaType) -> Result<usize, OgonBridgeError> {
    for (index, candidate) in gatypes.iter().enumerate() {
        if candidate == ty {
            return Ok(index);
        }
    }
    Err(node_error(
        MODULE_NODE_ID,
        "GA instruction type was not collected",
    ))
}

fn push_function_nodes(graph: &mut OgonGraph, module: &Module) -> Result<(), OgonBridgeError> {
    for (fi, func) in module.functions.iter().enumerate() {
        let mut node = OgonNode::new(FUNCTION_TYPE, format!("fn_{fi}"))
            .with_attribute("index", int_value(fi, "function index")?)
            .with_attribute("name", OgonValue::String(func.name.clone()))
            .with_attribute(
                "param_count",
                int_value(func.params.len(), "function parameter count")?,
            )
            .with_attribute(
                "inst_count",
                int_value(func.insts.len(), "function instruction count")?,
            );
        if let Some(ret) = func.ret {
            node = node.with_attribute("ret", OgonValue::Int(i64::from(ret.0)));
        }
        add_node(graph, node)?;
    }
    Ok(())
}

fn inst_node_id(fi: usize, ii: usize) -> String {
    format!("fn_{fi}_inst_{ii}")
}

fn push_inst_node_attrs(
    node: OgonNode,
    inst: &Inst,
    dst: Option<Value>,
) -> Result<OgonNode, OgonBridgeError> {
    let mut node = node.with_attribute("op", OgonValue::String(inst.canonical_name().to_string()));
    if let Some(dst) = dst {
        node = node.with_attribute("dst", OgonValue::Int(i64::from(dst.0)));
    }
    node = match inst {
        Inst::Const { value, .. } => {
            node.with_attribute("value", OgonValue::Float(f64::from(*value)))
        }
        Inst::FAdd { lhs, rhs, .. }
        | Inst::FMul { lhs, rhs, .. }
        | Inst::FDiv { lhs, rhs, .. }
        | Inst::GeomMul { lhs, rhs, .. }
        | Inst::GaAdd { lhs, rhs, .. }
        | Inst::GaSub { lhs, rhs, .. }
        | Inst::Wedge { lhs, rhs, .. }
        | Inst::LeftContraction { lhs, rhs, .. } => node
            .with_attribute("lhs", OgonValue::Int(i64::from(lhs.0)))
            .with_attribute("rhs", OgonValue::Int(i64::from(rhs.0))),
        Inst::FSqrt { src, .. }
        | Inst::FSin { src, .. }
        | Inst::FCos { src, .. }
        | Inst::Exp { src, .. }
        | Inst::Reverse { src, .. } => node.with_attribute("src", OgonValue::Int(i64::from(src.0))),
        Inst::GradeProject { src, grade, .. } => node
            .with_attribute("src", OgonValue::Int(i64::from(src.0)))
            .with_attribute("grade", OgonValue::Int(i64::from(*grade))),
        Inst::GaScale { src, scalar, .. } => node
            .with_attribute("src", OgonValue::Int(i64::from(src.0)))
            .with_attribute("scalar", OgonValue::Int(i64::from(scalar.0))),
        Inst::Load { slot, .. } => node.with_attribute("slot", OgonValue::Int(i64::from(*slot))),
        Inst::Store { src, slot } => node
            .with_attribute("src", OgonValue::Int(i64::from(src.0)))
            .with_attribute("slot", OgonValue::Int(i64::from(*slot))),
        Inst::Sandwich { m, a, .. } => node
            .with_attribute("m", OgonValue::Int(i64::from(m.0)))
            .with_attribute("a", OgonValue::Int(i64::from(a.0))),
    };
    Ok(node)
}

fn push_inst_nodes(graph: &mut OgonGraph, module: &Module) -> Result<(), OgonBridgeError> {
    for (fi, func) in module.functions.iter().enumerate() {
        for (ii, inst) in func.insts.iter().enumerate() {
            let node = OgonNode::new(INST_TYPE, inst_node_id(fi, ii))
                .with_attribute("function", int_value(fi, "function index")?)
                .with_attribute("index", int_value(ii, "instruction index")?);
            let node = push_inst_node_attrs(node, inst, inst.dst())?;
            add_node(graph, node)?;
        }
    }
    Ok(())
}

fn push_contains_edges(graph: &mut OgonGraph, module: &Module) -> Result<(), OgonBridgeError> {
    for fi in 0..module.functions.len() {
        let edge = OgonEdge::directed(
            EDGE_CONTAINS,
            vec![endpoint(MODULE_NODE_ID, 0, OgonRole::Out)],
            vec![endpoint(
                &format!("fn_{fi}"),
                checked_to_u32(fi, "function index")?,
                OgonRole::In,
            )],
        );
        add_edge(graph, edge)?;
    }
    Ok(())
}

fn push_signature_edges(
    graph: &mut OgonGraph,
    gatypes: &[GaType],
    signatures: &[Signature],
) -> Result<(), OgonBridgeError> {
    for (gi, ty) in gatypes.iter().enumerate() {
        let sig_index = signatures
            .iter()
            .position(|sig| *sig == ty.sig)
            .ok_or_else(|| node_error(MODULE_NODE_ID, "signature was not collected"))?;
        let edge = OgonEdge::directed(
            EDGE_HAS_SIGNATURE,
            vec![endpoint(&format!("gatype_{gi}"), 0, OgonRole::Out)],
            vec![endpoint(&format!("sig_{sig_index}"), 0, OgonRole::In)],
        );
        add_edge(graph, edge)?;
    }
    Ok(())
}

fn push_type_edges(
    graph: &mut OgonGraph,
    module: &Module,
    gatypes: &[GaType],
) -> Result<(), OgonBridgeError> {
    for (fi, func) in module.functions.iter().enumerate() {
        for (ii, inst) in func.insts.iter().enumerate() {
            match inst {
                Inst::GeomMul { ty, .. }
                | Inst::Sandwich { ty, .. }
                | Inst::Exp { ty, .. }
                | Inst::GaAdd { ty, .. }
                | Inst::GaSub { ty, .. }
                | Inst::GaScale { ty, .. }
                | Inst::Reverse { ty, .. }
                | Inst::GradeProject { ty, .. }
                | Inst::Wedge { ty, .. }
                | Inst::LeftContraction { ty, .. } => {
                    let gi = ga_type_index(gatypes, ty)?;
                    let edge = OgonEdge::directed(
                        EDGE_HAS_TYPE,
                        vec![endpoint(&inst_node_id(fi, ii), 0, OgonRole::Out)],
                        vec![endpoint(&format!("gatype_{gi}"), 0, OgonRole::In)],
                    );
                    add_edge(graph, edge)?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn value_defs_for_function(
    fi: usize,
    func: &Function,
) -> Result<BTreeMap<Value, (String, u32)>, OgonBridgeError> {
    let mut defs = BTreeMap::new();
    let fn_id = format!("fn_{fi}");
    for (pi, value) in func.params.iter().enumerate() {
        defs.insert(
            *value,
            (fn_id.clone(), checked_to_u32(pi, "parameter index")?),
        );
    }
    for (ii, inst) in func.insts.iter().enumerate() {
        if let Some(dst) = inst.dst() {
            defs.insert(dst, (inst_node_id(fi, ii), 0));
        }
    }
    Ok(defs)
}

fn push_param_edges(graph: &mut OgonGraph, module: &Module) -> Result<(), OgonBridgeError> {
    for (fi, func) in module.functions.iter().enumerate() {
        let fn_id = format!("fn_{fi}");
        for (pi, value) in func.params.iter().enumerate() {
            let edge = OgonEdge::directed(
                EDGE_PARAM,
                vec![endpoint(MODULE_NODE_ID, 0, OgonRole::Out)],
                vec![endpoint(
                    &fn_id,
                    checked_to_u32(pi, "parameter index")?,
                    OgonRole::In,
                )],
            )
            .with_attribute("value", OgonValue::Int(i64::from(value.0)));
            add_edge(graph, edge)?;
        }
    }
    Ok(())
}

fn push_ssa_edges(graph: &mut OgonGraph, module: &Module) -> Result<(), OgonBridgeError> {
    for (fi, func) in module.functions.iter().enumerate() {
        let defs = value_defs_for_function(fi, func)?;
        for (ii, inst) in func.insts.iter().enumerate() {
            let operands = inst.referenced_values();
            if operands.is_empty() {
                continue;
            }
            let mut sources = Vec::with_capacity(operands.len());
            for value in operands {
                let (node_id, port) = defs
                    .get(&value)
                    .ok_or(OgonBridgeError::Ir(IrError::UndefinedValue(value)))?;
                sources.push(endpoint(node_id, *port, OgonRole::Out));
            }
            let edge = OgonEdge::directed(
                EDGE_SSA_USE,
                sources,
                vec![endpoint(&inst_node_id(fi, ii), 0, OgonRole::In)],
            );
            add_edge(graph, edge)?;
        }
    }
    Ok(())
}

fn push_ret_edges(graph: &mut OgonGraph, module: &Module) -> Result<(), OgonBridgeError> {
    for (fi, func) in module.functions.iter().enumerate() {
        let Some(ret) = func.ret else {
            continue;
        };
        let defs = value_defs_for_function(fi, func)?;
        let (node_id, port) = defs
            .get(&ret)
            .ok_or(OgonBridgeError::Ir(IrError::UndefinedValue(ret)))?;
        let edge = OgonEdge::directed(
            EDGE_RET,
            vec![endpoint(node_id, *port, OgonRole::Out)],
            vec![endpoint(&format!("fn_{fi}"), 0, OgonRole::In)],
        )
        .with_attribute("value", OgonValue::Int(i64::from(ret.0)));
        add_edge(graph, edge)?;
    }
    Ok(())
}

/// Convert a validated IR [`Module`] into a deterministic [`OgonDocument`].
///
/// The document metadata carries [`BRIDGE_FORMAT`] and
/// [`BRIDGE_SCHEMA_VERSION`]. Node and edge ordering is canonical: `Module`,
/// `Function`, `Inst`, `Signature`, `GaType` nodes; `contains`,
/// `has_signature`, `has_type`, `param`, `ssa_use`, `ret` edges.
///
/// # Errors
///
/// Returns [`OgonBridgeError::Ir`] when the module is invalid, or a typed
/// bridge error when a limit is exceeded or [`OgonGraph`] rejects a node/edge.
pub fn module_to_document(module: &Module) -> Result<OgonDocument, OgonBridgeError> {
    module.validate().map_err(OgonBridgeError::Ir)?;
    let _ = estimate_bridge_size(module)?;
    let (signatures, gatypes) = collect_types(module);
    let mut graph = OgonGraph::new();
    push_module_node(&mut graph, module)?;
    push_function_nodes(&mut graph, module)?;
    push_inst_nodes(&mut graph, module)?;
    push_signature_nodes(&mut graph, &signatures)?;
    push_gatype_nodes(&mut graph, &gatypes)?;
    push_contains_edges(&mut graph, module)?;
    push_signature_edges(&mut graph, &gatypes, &signatures)?;
    push_type_edges(&mut graph, module, &gatypes)?;
    push_param_edges(&mut graph, module)?;
    push_ssa_edges(&mut graph, module)?;
    push_ret_edges(&mut graph, module)?;
    let mut custom = BTreeMap::new();
    custom.insert("format".to_string(), BRIDGE_FORMAT.to_string());
    custom.insert("schema".to_string(), BRIDGE_SCHEMA_VERSION.to_string());
    let metadata = OgonMetadata {
        version: Some(OGON_VERSION.to_string()),
        author: None,
        description: None,
        custom,
    };
    Ok(OgonDocument::from_graph(graph, metadata))
}

/// Convert a module directly to canonical OGON v1 text.
///
/// # Errors
///
/// Returns a typed [`OgonBridgeError`] on validation/serialization failure.
pub fn module_to_ogon(module: &Module) -> Result<String, OgonBridgeError> {
    let document = module_to_document(module)?;
    Ok(document.to_ogon()?)
}

// ---------------------------------------------------------------------------
// OGON document -> IR
// ---------------------------------------------------------------------------

struct IndexedNodes<'a> {
    module: &'a OgonNode,
    functions: BTreeMap<usize, &'a OgonNode>,
    function_ids: BTreeMap<String, usize>,
    insts: BTreeMap<(usize, usize), &'a OgonNode>,
    inst_ids: BTreeMap<String, (usize, usize)>,
    signatures: BTreeMap<usize, Signature>,
    signature_ids: BTreeMap<String, usize>,
    gatype_masks: BTreeMap<usize, u64>,
    gatype_ids: BTreeMap<String, usize>,
    all_ids: BTreeSet<String>,
}

fn check_known_attrs(node: &OgonNode, allowed: &[&str]) -> Result<(), OgonBridgeError> {
    for key in node.attributes.keys() {
        if !allowed.iter().any(|name| *name == key) {
            return Err(attr_error(
                &node.id,
                key,
                "неизвестный атрибут (unknown attribute)",
            ));
        }
    }
    Ok(())
}

fn require_attr<'a>(node: &'a OgonNode, key: &str) -> Result<&'a OgonValue, OgonBridgeError> {
    node.get_attribute(key)
        .ok_or_else(|| attr_error(&node.id, key, "обязательный атрибут отсутствует"))
}

fn read_int_attr(node: &OgonNode, key: &str) -> Result<i64, OgonBridgeError> {
    require_attr(node, key)?
        .as_int()
        .ok_or_else(|| attr_error(&node.id, key, "ожидалось целое число"))
}

fn read_usize_attr(node: &OgonNode, key: &str) -> Result<usize, OgonBridgeError> {
    let value = read_int_attr(node, key)?;
    usize::try_from(value).map_err(|_| attr_error(&node.id, key, "отрицательное значение"))
}

fn read_u32_attr(node: &OgonNode, key: &str) -> Result<u32, OgonBridgeError> {
    let value = read_int_attr(node, key)?;
    u32::try_from(value).map_err(|_| attr_error(&node.id, key, "значение вне диапазона u32"))
}

fn read_u8_attr(node: &OgonNode, key: &str) -> Result<u8, OgonBridgeError> {
    let value = read_int_attr(node, key)?;
    u8::try_from(value).map_err(|_| attr_error(&node.id, key, "значение вне диапазона u8"))
}

fn read_optional_u32_attr(node: &OgonNode, key: &str) -> Result<Option<u32>, OgonBridgeError> {
    match node.get_attribute(key) {
        Some(value) => {
            let raw = value
                .as_int()
                .ok_or_else(|| attr_error(&node.id, key, "ожидалось целое число"))?;
            let parsed = u32::try_from(raw)
                .map_err(|_| attr_error(&node.id, key, "значение вне диапазона u32"))?;
            Ok(Some(parsed))
        }
        None => Ok(None),
    }
}

fn read_str_attr<'a>(node: &'a OgonNode, key: &str) -> Result<&'a str, OgonBridgeError> {
    require_attr(node, key)?
        .as_str()
        .ok_or_else(|| attr_error(&node.id, key, "ожидалась строка"))
}

fn read_f32_attr(node: &OgonNode, key: &str) -> Result<f32, OgonBridgeError> {
    let raw = require_attr(node, key)?
        .as_float()
        .ok_or_else(|| attr_error(&node.id, key, "ожидалось число с плавающей точкой"))?;
    if !raw.is_finite() {
        return Err(OgonBridgeError::InvalidFloat {
            node: node.id.clone(),
            key: key.to_string(),
        });
    }
    let value = raw as f32;
    if !value.is_finite() || f64::from(value).to_bits() != raw.to_bits() {
        return Err(OgonBridgeError::InvalidFloat {
            node: node.id.clone(),
            key: key.to_string(),
        });
    }
    Ok(value)
}

fn parse_mask_attr(node: &OgonNode, key: &str) -> Result<u64, OgonBridgeError> {
    let text = read_str_attr(node, key)?;
    let hex = text
        .strip_prefix("0x")
        .ok_or_else(|| attr_error(&node.id, key, "маска должна иметь формат 0x…"))?;
    if hex.len() != 16 || !hex.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return Err(attr_error(
            &node.id,
            key,
            "маска должна содержать ровно 16 шестнадцатеричных цифр",
        ));
    }
    u64::from_str_radix(hex, 16).map_err(|_| attr_error(&node.id, key, "недопустимая маска"))
}

fn check_contiguous(indices: &BTreeSet<usize>, what: &str) -> Result<(), OgonBridgeError> {
    for (expected, index) in indices.iter().enumerate() {
        if expected != *index {
            return Err(OgonBridgeError::UnsupportedDocument {
                message: format!("{what}: индексы должны быть непрерывны с 0"),
            });
        }
    }
    Ok(())
}

fn index_signature_node(
    node: &OgonNode,
    signatures: &mut BTreeMap<usize, Signature>,
    signature_ids: &mut BTreeMap<String, usize>,
) -> Result<(), OgonBridgeError> {
    check_known_attrs(node, &["index", "p", "q", "r", "dimension"])?;
    let index = read_usize_attr(node, "index")?;
    if node.id != format!("sig_{index}") {
        return Err(node_error(
            &node.id,
            "идентификатор Signature должен иметь вид sig_<index>",
        ));
    }
    let p = read_u8_attr(node, "p")?;
    let q = read_u8_attr(node, "q")?;
    let r = read_u8_attr(node, "r")?;
    let dimension = read_u8_attr(node, "dimension")?;
    let sig = Signature::new(p, q, r)?;
    if sig.dimension() != dimension {
        return Err(attr_error(
            &node.id,
            "dimension",
            "размерность не совпадает с p + q + r",
        ));
    }
    if signatures.insert(index, sig).is_some() {
        return Err(node_error(&node.id, "повторяющийся индекс Signature"));
    }
    signature_ids.insert(node.id.clone(), index);
    Ok(())
}

fn index_gatype_node(
    node: &OgonNode,
    gatype_masks: &mut BTreeMap<usize, u64>,
    gatype_ids: &mut BTreeMap<String, usize>,
) -> Result<(), OgonBridgeError> {
    check_known_attrs(node, &["index", "mask"])?;
    let index = read_usize_attr(node, "index")?;
    if node.id != format!("gatype_{index}") {
        return Err(node_error(
            &node.id,
            "идентификатор GaType должен иметь вид gatype_<index>",
        ));
    }
    let mask = parse_mask_attr(node, "mask")?;
    if gatype_masks.insert(index, mask).is_some() {
        return Err(node_error(&node.id, "повторяющийся индекс GaType"));
    }
    gatype_ids.insert(node.id.clone(), index);
    Ok(())
}

fn parse_nodes<'a>(graph: &'a OgonGraph) -> Result<IndexedNodes<'a>, OgonBridgeError> {
    let mut module: Option<&'a OgonNode> = None;
    let mut functions = BTreeMap::new();
    let mut function_ids = BTreeMap::new();
    let mut insts = BTreeMap::new();
    let mut inst_ids = BTreeMap::new();
    let mut signatures = BTreeMap::new();
    let mut signature_ids = BTreeMap::new();
    let mut gatype_masks = BTreeMap::new();
    let mut gatype_ids = BTreeMap::new();
    let mut all_ids = BTreeSet::new();
    for node in &graph.nodes {
        if node.id.is_empty() {
            return Err(node_error(&node.id, "пустой идентификатор узла"));
        }
        if !all_ids.insert(node.id.clone()) {
            return Err(OgonBridgeError::DuplicateNode {
                id: node.id.clone(),
            });
        }
        match node.type_name.as_str() {
            MODULE_TYPE => {
                check_known_attrs(node, &["function_count"])?;
                if node.id != MODULE_NODE_ID {
                    return Err(node_error(&node.id, "Module должен иметь id \"module\""));
                }
                if module.is_some() {
                    return Err(node_error(&node.id, "допустим только один узел Module"));
                }
                module = Some(node);
            }
            FUNCTION_TYPE => {
                check_known_attrs(node, &["index", "name", "param_count", "inst_count", "ret"])?;
                let index = read_usize_attr(node, "index")?;
                if node.id != format!("fn_{index}") {
                    return Err(node_error(
                        &node.id,
                        "идентификатор Function должен иметь вид fn_<index>",
                    ));
                }
                if functions.insert(index, node).is_some() {
                    return Err(node_error(&node.id, "повторяющийся индекс Function"));
                }
                function_ids.insert(node.id.clone(), index);
            }
            INST_TYPE => {
                let function_index = read_usize_attr(node, "function")?;
                let index = read_usize_attr(node, "index")?;
                if node.id != inst_node_id(function_index, index) {
                    return Err(node_error(
                        &node.id,
                        "идентификатор Inst не совпадает с fn_<fn>_inst_<inst>",
                    ));
                }
                if insts.insert((function_index, index), node).is_some() {
                    return Err(node_error(&node.id, "повторяющийся Inst"));
                }
                inst_ids.insert(node.id.clone(), (function_index, index));
            }
            SIGNATURE_TYPE => {
                index_signature_node(node, &mut signatures, &mut signature_ids)?;
            }
            GATYPE_TYPE => {
                index_gatype_node(node, &mut gatype_masks, &mut gatype_ids)?;
            }
            other => {
                return Err(OgonBridgeError::UnsupportedDocument {
                    message: format!("неизвестный тип узла @{other}"),
                });
            }
        }
    }
    let module = module.ok_or(OgonBridgeError::MissingNode {
        expected_type: MODULE_TYPE,
    })?;
    Ok(IndexedNodes {
        module,
        functions,
        function_ids,
        insts,
        inst_ids,
        signatures,
        signature_ids,
        gatype_masks,
        gatype_ids,
        all_ids,
    })
}

struct RetEdge {
    source_id: String,
    source_port: u32,
    value: Value,
}

struct ParsedEdges {
    contains: BTreeMap<String, usize>,
    has_signature: BTreeMap<String, String>,
    has_type: BTreeMap<String, String>,
    params: BTreeMap<String, BTreeMap<usize, Value>>,
    uses: BTreeMap<String, Vec<(String, u32)>>,
    rets: BTreeMap<String, RetEdge>,
}

fn check_edge_attrs(
    index: usize,
    edge: &OgonEdge,
    allowed: &[&str],
) -> Result<(), OgonBridgeError> {
    for key in edge.attributes.keys() {
        if !allowed.iter().any(|name| *name == key) {
            return Err(edge_error(index, format!("неизвестный атрибут {key:?}")));
        }
    }
    Ok(())
}

fn split_directed_endpoints(
    index: usize,
    edge: &OgonEdge,
) -> Result<(&[OgonEndpoint], &OgonEndpoint), OgonBridgeError> {
    if edge.bidirectional || !edge.backward_endpoints.is_empty() || !edge.backward_type.is_empty() {
        return Err(edge_error(index, "ожидалось однонаправленное гиперребро"));
    }
    if edge.forward_endpoints.len() < 2 {
        return Err(edge_error(
            index,
            "гиперребро должно содержать источник(и) и цель",
        ));
    }
    let Some((target, sources)) = edge.forward_endpoints.split_last() else {
        return Err(edge_error(index, "пустое гиперребро"));
    };
    for source in sources {
        if source.role != OgonRole::Out {
            return Err(edge_error(index, "у источника ожидалась роль out"));
        }
    }
    if target.role != OgonRole::In {
        return Err(edge_error(index, "у цели ожидалась роль in"));
    }
    Ok((sources, target))
}

fn check_endpoint_nodes(
    index: usize,
    sources: &[OgonEndpoint],
    target: &OgonEndpoint,
    nodes: &IndexedNodes<'_>,
) -> Result<(), OgonBridgeError> {
    for source in sources {
        if !nodes.all_ids.contains(&source.node_id) {
            return Err(edge_error(
                index,
                format!(
                    "источник ссылается на неизвестный узел {:?}",
                    source.node_id
                ),
            ));
        }
    }
    if !nodes.all_ids.contains(&target.node_id) {
        return Err(edge_error(
            index,
            format!("цель ссылается на неизвестный узел {:?}", target.node_id),
        ));
    }
    Ok(())
}

fn parse_contains_edge(
    index: usize,
    edge: &OgonEdge,
    sources: &[OgonEndpoint],
    target: &OgonEndpoint,
    nodes: &IndexedNodes<'_>,
    out: &mut ParsedEdges,
) -> Result<(), OgonBridgeError> {
    check_edge_attrs(index, edge, &[])?;
    if sources.len() != 1 || sources[0].node_id != nodes.module.id || sources[0].port != 0 {
        return Err(edge_error(index, "contains: ожидался источник Module"));
    }
    let Some(fi) = nodes.function_ids.get(&target.node_id) else {
        return Err(edge_error(index, "contains: цель не является Function"));
    };
    let port = usize::try_from(target.port)
        .map_err(|_| edge_error(index, "contains: переполнение порта"))?;
    if port != *fi {
        return Err(edge_error(
            index,
            "contains: порт цели не равен индексу функции",
        ));
    }
    if out.contains.insert(target.node_id.clone(), port).is_some() {
        return Err(edge_error(
            index,
            "contains: повторяющееся ребро для функции",
        ));
    }
    Ok(())
}

fn parse_signature_edge(
    index: usize,
    edge: &OgonEdge,
    sources: &[OgonEndpoint],
    target: &OgonEndpoint,
    nodes: &IndexedNodes<'_>,
    out: &mut ParsedEdges,
) -> Result<(), OgonBridgeError> {
    check_edge_attrs(index, edge, &[])?;
    if sources.len() != 1 || sources[0].port != 0 || target.port != 0 {
        return Err(edge_error(
            index,
            "has_signature: неверные порты/число концов",
        ));
    }
    let source_id = &sources[0].node_id;
    if !nodes.gatype_ids.contains_key(source_id) {
        return Err(edge_error(
            index,
            "has_signature: источник не является GaType",
        ));
    }
    if !nodes.signature_ids.contains_key(&target.node_id) {
        return Err(edge_error(
            index,
            "has_signature: цель не является Signature",
        ));
    }
    if out
        .has_signature
        .insert(source_id.clone(), target.node_id.clone())
        .is_some()
    {
        return Err(edge_error(
            index,
            "has_signature: повторяющееся ребро для GaType",
        ));
    }
    Ok(())
}

fn parse_type_edge(
    index: usize,
    edge: &OgonEdge,
    sources: &[OgonEndpoint],
    target: &OgonEndpoint,
    nodes: &IndexedNodes<'_>,
    out: &mut ParsedEdges,
) -> Result<(), OgonBridgeError> {
    check_edge_attrs(index, edge, &[])?;
    if sources.len() != 1 || sources[0].port != 0 || target.port != 0 {
        return Err(edge_error(index, "has_type: неверные порты/число концов"));
    }
    let source_id = &sources[0].node_id;
    if !nodes.inst_ids.contains_key(source_id) {
        return Err(edge_error(index, "has_type: источник не является Inst"));
    }
    if !nodes.gatype_ids.contains_key(&target.node_id) {
        return Err(edge_error(index, "has_type: цель не является GaType"));
    }
    if out
        .has_type
        .insert(source_id.clone(), target.node_id.clone())
        .is_some()
    {
        return Err(edge_error(index, "has_type: повторяющееся ребро для Inst"));
    }
    Ok(())
}

fn parse_param_edge(
    index: usize,
    edge: &OgonEdge,
    sources: &[OgonEndpoint],
    target: &OgonEndpoint,
    nodes: &IndexedNodes<'_>,
    out: &mut ParsedEdges,
) -> Result<(), OgonBridgeError> {
    check_edge_attrs(index, edge, &["value"])?;
    if sources.len() != 1 || sources[0].node_id != nodes.module.id || sources[0].port != 0 {
        return Err(edge_error(index, "param: ожидался источник Module"));
    }
    if !nodes.function_ids.contains_key(&target.node_id) {
        return Err(edge_error(index, "param: цель не является Function"));
    }
    let value_raw = read_edge_int(edge, index, "value")?;
    let value = u32::try_from(value_raw)
        .map_err(|_| edge_error(index, "param: value вне диапазона u32"))?;
    let port =
        usize::try_from(target.port).map_err(|_| edge_error(index, "param: переполнение порта"))?;
    let entry = out.params.entry(target.node_id.clone()).or_default();
    if entry.insert(port, Value(value)).is_some() {
        return Err(edge_error(index, "param: повторяющийся порт параметра"));
    }
    Ok(())
}

fn read_edge_int(edge: &OgonEdge, index: usize, key: &str) -> Result<i64, OgonBridgeError> {
    let value = edge
        .get_attribute(key)
        .ok_or_else(|| edge_error(index, format!("отсутствует атрибут {key:?}")))?;
    value
        .as_int()
        .ok_or_else(|| edge_error(index, format!("атрибут {key:?} должен быть целым")))
}

fn parse_ssa_edge(
    index: usize,
    edge: &OgonEdge,
    sources: &[OgonEndpoint],
    target: &OgonEndpoint,
    nodes: &IndexedNodes<'_>,
    out: &mut ParsedEdges,
) -> Result<(), OgonBridgeError> {
    check_edge_attrs(index, edge, &[])?;
    if sources.is_empty() || target.port != 0 {
        return Err(edge_error(index, "ssa_use: неверные порты/число концов"));
    }
    if !nodes.inst_ids.contains_key(&target.node_id) {
        return Err(edge_error(index, "ssa_use: цель не является Inst"));
    }
    let mut calls = Vec::with_capacity(sources.len());
    for source in sources {
        calls.push((source.node_id.clone(), source.port));
    }
    if out.uses.insert(target.node_id.clone(), calls).is_some() {
        return Err(edge_error(index, "ssa_use: повторяющееся ребро для Inst"));
    }
    Ok(())
}

fn parse_ret_edge(
    index: usize,
    edge: &OgonEdge,
    sources: &[OgonEndpoint],
    target: &OgonEndpoint,
    nodes: &IndexedNodes<'_>,
    out: &mut ParsedEdges,
) -> Result<(), OgonBridgeError> {
    check_edge_attrs(index, edge, &["value"])?;
    if sources.len() != 1 || target.port != 0 {
        return Err(edge_error(index, "ret: неверные порты/число концов"));
    }
    if !nodes.function_ids.contains_key(&target.node_id) {
        return Err(edge_error(index, "ret: цель не является Function"));
    }
    let value_raw = read_edge_int(edge, index, "value")?;
    let value =
        u32::try_from(value_raw).map_err(|_| edge_error(index, "ret: value вне диапазона u32"))?;
    let record = RetEdge {
        source_id: sources[0].node_id.clone(),
        source_port: sources[0].port,
        value: Value(value),
    };
    if out.rets.insert(target.node_id.clone(), record).is_some() {
        return Err(edge_error(index, "ret: повторяющееся ребро для Function"));
    }
    Ok(())
}

fn parse_edges(
    graph: &OgonGraph,
    nodes: &IndexedNodes<'_>,
) -> Result<ParsedEdges, OgonBridgeError> {
    let mut out = ParsedEdges {
        contains: BTreeMap::new(),
        has_signature: BTreeMap::new(),
        has_type: BTreeMap::new(),
        params: BTreeMap::new(),
        uses: BTreeMap::new(),
        rets: BTreeMap::new(),
    };
    for (index, edge) in graph.edges.iter().enumerate() {
        let (sources, target) = split_directed_endpoints(index, edge)?;
        check_endpoint_nodes(index, sources, target, nodes)?;
        match edge.forward_type.as_str() {
            EDGE_CONTAINS => parse_contains_edge(index, edge, sources, target, nodes, &mut out)?,
            EDGE_HAS_SIGNATURE => {
                parse_signature_edge(index, edge, sources, target, nodes, &mut out)?;
            }
            EDGE_HAS_TYPE => parse_type_edge(index, edge, sources, target, nodes, &mut out)?,
            EDGE_PARAM => parse_param_edge(index, edge, sources, target, nodes, &mut out)?,
            EDGE_SSA_USE => parse_ssa_edge(index, edge, sources, target, nodes, &mut out)?,
            EDGE_RET => parse_ret_edge(index, edge, sources, target, nodes, &mut out)?,
            other => {
                return Err(edge_error(
                    index,
                    format!("неизвестный тип гиперребра {other:?}"),
                ));
            }
        }
    }
    Ok(out)
}

fn validate_envelope(document: &OgonDocument) -> Result<(), OgonBridgeError> {
    if !document.schemas.is_empty() {
        return Err(OgonBridgeError::UnsupportedDocument {
            message: "схемы OGON в документе моста не поддерживаются".to_string(),
        });
    }
    let graph = &document.graph;
    if !graph.data_blocks.is_empty() || !graph.tables.is_empty() || !graph.templates.is_empty() {
        return Err(OgonBridgeError::UnsupportedDocument {
            message: "блоки @data/@table/@template не поддерживаются мостом".to_string(),
        });
    }
    let metadata = &document.metadata;
    if let Some(version) = &metadata.version {
        if version != OGON_VERSION {
            return Err(OgonBridgeError::UnsupportedDocument {
                message: format!("неподдерживаемая версия OGON {version:?}"),
            });
        }
    }
    if metadata.get("format") != Some(BRIDGE_FORMAT) {
        return Err(OgonBridgeError::UnsupportedDocument {
            message: "метаданные format не совпадают с 3tone-ga-ir".to_string(),
        });
    }
    if metadata.get("schema") != Some(BRIDGE_SCHEMA_VERSION) {
        return Err(OgonBridgeError::UnsupportedDocument {
            message: "неподдерживаемая версия схемы моста".to_string(),
        });
    }
    if graph.nodes.len() > MAX_BRIDGE_NODES {
        return Err(limit_error(
            "bridge node count",
            graph.nodes.len(),
            MAX_BRIDGE_NODES,
        ));
    }
    if graph.edges.len() > MAX_BRIDGE_EDGES {
        return Err(limit_error(
            "bridge edge count",
            graph.edges.len(),
            MAX_BRIDGE_EDGES,
        ));
    }
    Ok(())
}

fn resolve_gatypes(
    nodes: &IndexedNodes<'_>,
    edges: &ParsedEdges,
) -> Result<BTreeMap<String, GaType>, OgonBridgeError> {
    let mut by_node_id = BTreeMap::new();
    let mut used_signatures = BTreeSet::new();
    for (index, mask) in &nodes.gatype_masks {
        let node_id = format!("gatype_{index}");
        let Some(sig_id) = edges.has_signature.get(&node_id) else {
            return Err(node_error(&node_id, "отсутствует ребро has_signature"));
        };
        let Some(&sig_index) = nodes.signature_ids.get(sig_id) else {
            return Err(node_error(&node_id, "ссылка has_signature некорректна"));
        };
        let Some(sig) = nodes.signatures.get(&sig_index) else {
            return Err(node_error(&node_id, "сигнатура не найдена"));
        };
        let ty = GaType {
            sig: *sig,
            mask: BladeMask::new(*mask),
        };
        ty.validate()?;
        used_signatures.insert(sig_index);
        by_node_id.insert(node_id, ty);
    }
    for sig_index in nodes.signatures.keys() {
        if !used_signatures.contains(sig_index) {
            return Err(node_error(
                &format!("sig_{sig_index}"),
                "Signature не используется ни одним GaType",
            ));
        }
    }
    if by_node_id.len() != nodes.gatype_masks.len() {
        return Err(OgonBridgeError::UnsupportedDocument {
            message: "несогласованный набор GaType".to_string(),
        });
    }
    Ok(by_node_id)
}

fn check_sorted_indices(indices: &BTreeSet<usize>, what: &str) -> Result<(), OgonBridgeError> {
    if !indices.is_empty() && indices.iter().next() != Some(&0) {
        return Err(OgonBridgeError::UnsupportedDocument {
            message: format!("{what}: индексы должны начинаться с 0"),
        });
    }
    for (expected, index) in indices.iter().enumerate() {
        if expected != *index {
            return Err(OgonBridgeError::UnsupportedDocument {
                message: format!("{what}: индексы должны быть непрерывны"),
            });
        }
    }
    Ok(())
}

fn parse_inst_operand_attrs(node: &OgonNode, op: &str) -> Result<(), OgonBridgeError> {
    let keys = match op {
        "Const" => &["function", "index", "op", "dst", "value"][..],
        "FAdd" | "FMul" | "FDiv" | "GeomMul" | "GaAdd" | "GaSub" | "Wedge" | "LeftContraction" => {
            &["function", "index", "op", "dst", "lhs", "rhs"][..]
        }
        "FSqrt" | "FSin" | "FCos" | "Exp" | "Reverse" => {
            &["function", "index", "op", "dst", "src"][..]
        }
        "GradeProject" => &["function", "index", "op", "dst", "src", "grade"][..],
        "GaScale" => &["function", "index", "op", "dst", "src", "scalar"][..],
        "Load" => &["function", "index", "op", "dst", "slot"][..],
        "Store" => &["function", "index", "op", "src", "slot"][..],
        "Sandwich" => &["function", "index", "op", "dst", "m", "a"][..],
        _ => &["function", "index", "op"][..],
    };
    check_known_attrs(node, keys)
}

fn normalize_op_name(node: &OgonNode) -> Result<String, OgonBridgeError> {
    let raw = read_str_attr(node, "op")?;
    if matches!(
        raw,
        "Const"
            | "FAdd"
            | "FMul"
            | "FDiv"
            | "FSqrt"
            | "FSin"
            | "FCos"
            | "Load"
            | "Store"
            | "GeomMul"
            | "Sandwich"
            | "Exp"
            | "GaAdd"
            | "GaSub"
            | "GaScale"
            | "Reverse"
            | "GradeProject"
            | "Wedge"
            | "LeftContraction"
    ) {
        return Ok(raw.to_string());
    }
    let resolved = resolve_term(raw).ok_or_else(|| {
        attr_error(
            &node.id,
            "op",
            "неизвестная инструкция (unknown instruction)",
        )
    })?;
    if resolved.kind() != TermKind::Instruction || resolved == TermId::Ret {
        return Err(attr_error(
            &node.id,
            "op",
            "термин не является инструкцией IR",
        ));
    }
    Ok(resolved.canonical().to_string())
}

fn parse_const_inst(node: &OgonNode, dst: Value) -> Result<Inst, OgonBridgeError> {
    let value = read_f32_attr(node, "value")?;
    Ok(Inst::Const { dst, value })
}

fn parse_ga_inst(
    node: &OgonNode,
    op: &str,
    dst: Option<Value>,
    ty: GaType,
) -> Result<Inst, OgonBridgeError> {
    let inst = match op {
        "GeomMul" => Inst::GeomMul {
            dst: required_dst(node, dst)?,
            ty,
            lhs: Value(read_u32_attr(node, "lhs")?),
            rhs: Value(read_u32_attr(node, "rhs")?),
        },
        "Sandwich" => Inst::Sandwich {
            dst: required_dst(node, dst)?,
            ty,
            m: Value(read_u32_attr(node, "m")?),
            a: Value(read_u32_attr(node, "a")?),
        },
        "Exp" => Inst::Exp {
            dst: required_dst(node, dst)?,
            ty,
            src: Value(read_u32_attr(node, "src")?),
        },
        "GaAdd" => Inst::GaAdd {
            dst: required_dst(node, dst)?,
            ty,
            lhs: Value(read_u32_attr(node, "lhs")?),
            rhs: Value(read_u32_attr(node, "rhs")?),
        },
        "GaSub" => Inst::GaSub {
            dst: required_dst(node, dst)?,
            ty,
            lhs: Value(read_u32_attr(node, "lhs")?),
            rhs: Value(read_u32_attr(node, "rhs")?),
        },
        "GaScale" => Inst::GaScale {
            dst: required_dst(node, dst)?,
            ty,
            src: Value(read_u32_attr(node, "src")?),
            scalar: Value(read_u32_attr(node, "scalar")?),
        },
        "Reverse" => Inst::Reverse {
            dst: required_dst(node, dst)?,
            ty,
            src: Value(read_u32_attr(node, "src")?),
        },
        "GradeProject" => Inst::GradeProject {
            dst: required_dst(node, dst)?,
            ty,
            src: Value(read_u32_attr(node, "src")?),
            grade: read_u8_attr(node, "grade")?,
        },
        "Wedge" => Inst::Wedge {
            dst: required_dst(node, dst)?,
            ty,
            lhs: Value(read_u32_attr(node, "lhs")?),
            rhs: Value(read_u32_attr(node, "rhs")?),
        },
        "LeftContraction" => Inst::LeftContraction {
            dst: required_dst(node, dst)?,
            ty,
            lhs: Value(read_u32_attr(node, "lhs")?),
            rhs: Value(read_u32_attr(node, "rhs")?),
        },
        _ => return Err(attr_error(&node.id, "op", "неподдерживаемая инструкция")),
    };
    Ok(inst)
}
fn parse_inst_from_node(
    node: &OgonNode,
    gatypes: &BTreeMap<String, GaType>,
    edges: &ParsedEdges,
    used_gatypes: &mut BTreeSet<String>,
) -> Result<Inst, OgonBridgeError> {
    let op = normalize_op_name(node)?;
    parse_inst_operand_attrs(node, &op)?;
    let dst = read_optional_u32_attr(node, "dst")?.map(Value);
    let inst = match op.as_str() {
        "Const" => {
            let dst = dst.ok_or_else(|| attr_error(&node.id, "dst", "обязателен для Const"))?;
            parse_const_inst(node, dst)?
        }
        "FAdd" => Inst::FAdd {
            dst: required_dst(node, dst)?,
            lhs: Value(read_u32_attr(node, "lhs")?),
            rhs: Value(read_u32_attr(node, "rhs")?),
        },
        "FMul" => Inst::FMul {
            dst: required_dst(node, dst)?,
            lhs: Value(read_u32_attr(node, "lhs")?),
            rhs: Value(read_u32_attr(node, "rhs")?),
        },
        "FDiv" => Inst::FDiv {
            dst: required_dst(node, dst)?,
            lhs: Value(read_u32_attr(node, "lhs")?),
            rhs: Value(read_u32_attr(node, "rhs")?),
        },
        "FSqrt" => Inst::FSqrt {
            dst: required_dst(node, dst)?,
            src: Value(read_u32_attr(node, "src")?),
        },
        "FSin" => Inst::FSin {
            dst: required_dst(node, dst)?,
            src: Value(read_u32_attr(node, "src")?),
        },
        "FCos" => Inst::FCos {
            dst: required_dst(node, dst)?,
            src: Value(read_u32_attr(node, "src")?),
        },
        "Load" => Inst::Load {
            dst: required_dst(node, dst)?,
            slot: read_u32_attr(node, "slot")?,
        },
        "Store" => {
            if dst.is_some() {
                return Err(attr_error(&node.id, "dst", "Store не имеет dst"));
            }
            Inst::Store {
                src: Value(read_u32_attr(node, "src")?),
                slot: read_u32_attr(node, "slot")?,
            }
        }
        "GeomMul" | "Sandwich" | "Exp" | "GaAdd" | "GaSub" | "GaScale" | "Reverse"
        | "GradeProject" | "Wedge" | "LeftContraction" => {
            let ty = lookup_inst_gatype(node, gatypes, edges, used_gatypes)?;
            parse_ga_inst(node, op.as_str(), dst, ty)?
        }
        _ => {
            return Err(attr_error(&node.id, "op", "неподдерживаемая инструкция"));
        }
    };
    if !inst.is_ga() && edges.has_type.contains_key(&node.id) {
        return Err(node_error(
            &node.id,
            "не-GA инструкция не должна иметь ребро has_type",
        ));
    }
    Ok(inst)
}

fn required_dst(node: &OgonNode, dst: Option<Value>) -> Result<Value, OgonBridgeError> {
    dst.ok_or_else(|| attr_error(&node.id, "dst", "обязательный атрибут dst отсутствует"))
}

fn lookup_inst_gatype(
    node: &OgonNode,
    gatypes: &BTreeMap<String, GaType>,
    edges: &ParsedEdges,
    used_gatypes: &mut BTreeSet<String>,
) -> Result<GaType, OgonBridgeError> {
    let Some(type_id) = edges.has_type.get(&node.id) else {
        return Err(node_error(
            &node.id,
            "GA инструкция должна иметь ребро has_type",
        ));
    };
    let Some(ty) = gatypes.get(type_id) else {
        return Err(node_error(
            &node.id,
            "ссылка has_type указывает на неизвестный GaType",
        ));
    };
    used_gatypes.insert(type_id.clone());
    Ok(*ty)
}

fn parse_function_params(
    node: &OgonNode,
    edges: &ParsedEdges,
    param_count: usize,
) -> Result<Vec<Value>, OgonBridgeError> {
    let by_port = edges.params.get(&node.id);
    let actual = by_port.map_or(0, BTreeMap::len);
    if actual != param_count {
        return Err(node_error(
            &node.id,
            "число param-рёбер не совпадает с param_count",
        ));
    }
    let mut params = Vec::with_capacity(param_count);
    for port in 0..param_count {
        let value = by_port
            .and_then(|map| map.get(&port))
            .ok_or_else(|| node_error(&node.id, "отсутствует param-ребро для порта"))?;
        params.push(*value);
    }
    Ok(params)
}

fn parse_function(
    fi: usize,
    node: &OgonNode,
    nodes: &IndexedNodes<'_>,
    edges: &ParsedEdges,
    gatypes: &BTreeMap<String, GaType>,
    used_gatypes: &mut BTreeSet<String>,
    inst_locations: &mut BTreeMap<String, (usize, usize)>,
) -> Result<Function, OgonBridgeError> {
    let name = read_str_attr(node, "name")?.to_string();
    let param_count = read_usize_attr(node, "param_count")?;
    if param_count > MAX_PARAMS {
        return Err(limit_error(
            "function parameter count",
            param_count,
            MAX_PARAMS,
        ));
    }
    let inst_count = read_usize_attr(node, "inst_count")?;
    if inst_count > MAX_INSTS_PER_FUNCTION {
        return Err(limit_error(
            "function instruction count",
            inst_count,
            MAX_INSTS_PER_FUNCTION,
        ));
    }
    let params = parse_function_params(node, edges, param_count)?;
    let ret = read_optional_u32_attr(node, "ret")?.map(Value);
    let indices: BTreeSet<usize> = nodes
        .insts
        .range((fi, 0)..=(fi, usize::MAX))
        .map(|((_, inst_index), _)| *inst_index)
        .collect();
    if indices.len() != inst_count {
        return Err(node_error(
            &node.id,
            "число Inst-узлов не совпадает с inst_count",
        ));
    }
    check_sorted_indices(&indices, "Inst")?;
    if let Some(&port) = edges.contains.get(&node.id) {
        if port != fi {
            return Err(node_error(
                &node.id,
                "порт contains не равен индексу функции",
            ));
        }
    } else {
        return Err(node_error(&node.id, "отсутствует ребро contains"));
    }
    let mut insts = Vec::with_capacity(inst_count);
    for ii in 0..inst_count {
        let inst_node = nodes
            .insts
            .get(&(fi, ii))
            .ok_or_else(|| node_error(&node.id, "не найдена инструкция функции"))?;
        let inst = parse_inst_from_node(inst_node, gatypes, edges, used_gatypes)?;
        inst_locations.insert(inst_node.id.clone(), (fi, ii));
        insts.push(inst);
    }
    Ok(Function::new(name, params, insts, ret))
}

fn validate_ssa_edges(
    module: &Module,
    edges: &ParsedEdges,
    inst_locations: &BTreeMap<String, (usize, usize)>,
) -> Result<(), OgonBridgeError> {
    for node_id in edges.uses.keys() {
        if !inst_locations.contains_key(node_id) {
            return Err(node_error(
                node_id,
                "ssa_use ссылается на неизвестную инструкцию",
            ));
        }
    }
    let mut defs_by_function: Vec<BTreeMap<Value, (String, u32)>> = Vec::new();
    for (fi, func) in module.functions.iter().enumerate() {
        let mut defs = BTreeMap::new();
        let fn_id = format!("fn_{fi}");
        for (pi, value) in func.params.iter().enumerate() {
            let port = u32::try_from(pi)
                .map_err(|_| node_error(&fn_id, "переполнение порта параметра"))?;
            defs.insert(*value, (fn_id.clone(), port));
        }
        for (ii, inst) in func.insts.iter().enumerate() {
            if let Some(dst) = inst.dst() {
                defs.insert(dst, (inst_node_id(fi, ii), 0));
            }
        }
        defs_by_function.push(defs);
    }
    for (fi, func) in module.functions.iter().enumerate() {
        for (ii, inst) in func.insts.iter().enumerate() {
            let node_id = inst_node_id(fi, ii);
            let expected = inst.referenced_values();
            let actual = edges.uses.get(&node_id);
            if expected.is_empty() {
                if actual.is_some() {
                    return Err(node_error(
                        &node_id,
                        "ssa_use присутствует у инструкции без операндов",
                    ));
                }
                continue;
            }
            let Some(actual) = actual else {
                return Err(node_error(&node_id, "отсутствует ребро ssa_use"));
            };
            if actual.len() != expected.len() {
                return Err(node_error(
                    &node_id,
                    "число источников ssa_use не совпадает с числом операндов",
                ));
            }
            for (value, (source_id, source_port)) in expected.iter().zip(actual.iter()) {
                let Some((expected_id, expected_port)) =
                    defs_by_function.get(fi).and_then(|map| map.get(value))
                else {
                    return Err(nodes_error_undefined(&node_id, *value));
                };
                if source_id != expected_id || source_port != expected_port {
                    return Err(node_error(
                        &node_id,
                        "ssa_use не совпадает с определением SSA-значения",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn nodes_error_undefined(node_id: &str, value: Value) -> OgonBridgeError {
    node_error(
        node_id,
        format!("используется неопределённое SSA-значение {}", value.0),
    )
}

fn validate_ret_edges(
    module: &Module,
    nodes: &IndexedNodes<'_>,
    edges: &ParsedEdges,
) -> Result<(), OgonBridgeError> {
    for fn_id in edges.rets.keys() {
        if !nodes.function_ids.contains_key(fn_id) {
            return Err(node_error(fn_id, "ret ссылается на неизвестную функцию"));
        }
    }
    for (fi, func) in module.functions.iter().enumerate() {
        let fn_id = format!("fn_{fi}");
        let actual = edges.rets.get(&fn_id);
        let mut defs = BTreeMap::new();
        for (pi, value) in func.params.iter().enumerate() {
            let port = u32::try_from(pi)
                .map_err(|_| node_error(&fn_id, "переполнение порта параметра"))?;
            defs.insert(*value, (fn_id.clone(), port));
        }
        for (ii, inst) in func.insts.iter().enumerate() {
            if let Some(dst) = inst.dst() {
                defs.insert(dst, (inst_node_id(fi, ii), 0));
            }
        }
        match (func.ret, actual) {
            (Some(ret), Some(edge)) => {
                if edge.value != ret {
                    return Err(node_error(&fn_id, "атрибут value не совпадает с ret"));
                }
                let Some((expected_id, expected_port)) = defs.get(&ret) else {
                    return Err(nodes_error_undefined(&fn_id, ret));
                };
                if edge.source_id != *expected_id || edge.source_port != *expected_port {
                    return Err(node_error(
                        &fn_id,
                        "источник ret не совпадает с определением возвращаемого значения",
                    ));
                }
            }
            (Some(_), None) => {
                return Err(node_error(&fn_id, "отсутствует ребро ret"));
            }
            (None, Some(_)) => {
                return Err(node_error(
                    &fn_id,
                    "ret присутствует при отсутствии возврата",
                ));
            }
            (None, None) => {}
        }
    }
    Ok(())
}

fn validate_gatype_usage(
    nodes: &IndexedNodes<'_>,
    used_gatypes: &BTreeSet<String>,
) -> Result<(), OgonBridgeError> {
    for index in nodes.gatype_masks.keys() {
        let id = format!("gatype_{index}");
        if !used_gatypes.contains(&id) {
            return Err(node_error(
                &id,
                "GaType не используется ни одной инструкцией",
            ));
        }
    }
    for id in used_gatypes {
        if !nodes.gatype_ids.contains_key(id) {
            return Err(node_error(id, "неизвестный GaType"));
        }
    }
    Ok(())
}

/// Convert an OGON document back into a validated IR [`Module`].
///
/// The importer validates metadata, node/edge schema, canonical ids,
/// contiguous indices, SSA def-use/param/ret hyperedges and the final IR.
///
/// # Errors
///
/// Returns a typed [`OgonBridgeError`] when the document is not a valid GA IR
/// bridge document.
pub fn document_to_module(document: &OgonDocument) -> Result<Module, OgonBridgeError> {
    validate_envelope(document)?;
    let nodes = parse_nodes(&document.graph)?;
    let edges = parse_edges(&document.graph, &nodes)?;
    let function_indices: BTreeSet<usize> = nodes.functions.keys().copied().collect();
    check_contiguous(&function_indices, "Function")?;
    let signature_indices: BTreeSet<usize> = nodes.signatures.keys().copied().collect();
    check_contiguous(&signature_indices, "Signature")?;
    let gatype_indices: BTreeSet<usize> = nodes.gatype_masks.keys().copied().collect();
    check_contiguous(&gatype_indices, "GaType")?;
    let module_node = nodes.module;
    let declared_functions = read_usize_attr(module_node, "function_count")?;
    if declared_functions != nodes.functions.len() {
        return Err(node_error(
            &module_node.id,
            "function_count не совпадает с числом Function-узлов",
        ));
    }
    if declared_functions > MAX_FUNCTIONS {
        return Err(limit_error(
            "module function count",
            declared_functions,
            MAX_FUNCTIONS,
        ));
    }
    for ((fi, _), node) in &nodes.insts {
        if !nodes.functions.contains_key(fi) {
            return Err(node_error(
                &node.id,
                "Inst ссылается на несуществующий индекс функции",
            ));
        }
    }
    let gatypes = resolve_gatypes(&nodes, &edges)?;
    let mut used_gatypes = BTreeSet::new();
    let mut inst_locations = BTreeMap::new();
    let mut functions = Vec::new();
    for (fi, node) in &nodes.functions {
        functions.push(parse_function(
            *fi,
            node,
            &nodes,
            &edges,
            &gatypes,
            &mut used_gatypes,
            &mut inst_locations,
        )?);
    }
    validate_gatype_usage(&nodes, &used_gatypes)?;
    let module = Module::new(functions);
    module.validate().map_err(OgonBridgeError::Ir)?;
    validate_ssa_edges(&module, &edges, &inst_locations)?;
    validate_ret_edges(&module, &nodes, &edges)?;
    Ok(module)
}

/// Parse OGON v1 text and convert it into a validated IR [`Module`].
///
/// # Errors
///
/// Returns a typed [`OgonBridgeError`] on OGON parse or schema/IR validation
/// failure.
pub fn ogon_to_module(source: &str) -> Result<Module, OgonBridgeError> {
    let document = OgonDocument::parse(source)?;
    document_to_module(&document)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_backend::lower::lower_ga_ops;

    fn pga_type() -> GaType {
        GaType {
            sig: Signature::PGA3D,
            mask: BladeMask::full(4).unwrap(),
        }
    }

    fn ga_module() -> Module {
        let ty = pga_type();
        let f = Function::new(
            "motor",
            vec![Value(0), Value(1)],
            vec![
                Inst::GeomMul {
                    dst: Value(2),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::Sandwich {
                    dst: Value(3),
                    ty,
                    m: Value(2),
                    a: Value(0),
                },
                Inst::Exp {
                    dst: Value(4),
                    ty,
                    src: Value(3),
                },
            ],
            None,
        );
        Module::new(vec![f])
    }

    fn scalar_module() -> Module {
        let f = Function::new(
            "scalar",
            vec![Value(10), Value(11)],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: -0.0,
                },
                Inst::FMul {
                    dst: Value(2),
                    lhs: Value(10),
                    rhs: Value(11),
                },
                Inst::FAdd {
                    dst: Value(3),
                    lhs: Value(2),
                    rhs: Value(1),
                },
                Inst::FDiv {
                    dst: Value(4),
                    lhs: Value(3),
                    rhs: Value(10),
                },
                Inst::FSqrt {
                    dst: Value(5),
                    src: Value(11),
                },
                Inst::FSin {
                    dst: Value(6),
                    src: Value(5),
                },
                Inst::FCos {
                    dst: Value(7),
                    src: Value(6),
                },
                Inst::Load {
                    dst: Value(8),
                    slot: 2,
                },
                Inst::Store {
                    src: Value(7),
                    slot: 2,
                },
            ],
            Some(Value(7)),
        );
        Module::new(vec![f])
    }

    #[test]
    fn roundtrip_preserves_ga_module() {
        let module = ga_module();
        let document = module_to_document(&module).unwrap();
        let restored = document_to_module(&document).unwrap();
        assert_eq!(restored, module);
        let text = module_to_ogon(&module).unwrap();
        let parsed = ogon_to_module(&text).unwrap();
        assert_eq!(parsed, module);
        // Document text roundtrip is lossless as well.
        let reparsed = OgonDocument::parse(&text).unwrap();
        assert_eq!(reparsed, document);
    }

    #[test]
    fn roundtrip_preserves_lowered_scalar_ir() {
        let lowered = lower_ga_ops(&ga_module()).unwrap();
        assert!(lowered
            .functions
            .iter()
            .all(|f| f.insts.iter().all(|i| !i.is_ga())));
        let restored = document_to_module(&module_to_document(&lowered).unwrap()).unwrap();
        assert_eq!(restored, lowered);
        let text = module_to_ogon(&lowered).unwrap();
        assert_eq!(ogon_to_module(&text).unwrap(), lowered);
    }

    #[test]
    fn roundtrip_preserves_all_scalar_ops_and_negative_zero() {
        let module = scalar_module();
        let document = module_to_document(&module).unwrap();
        let restored = document_to_module(&document).unwrap();
        assert_eq!(restored, module);
        let text = module_to_ogon(&module).unwrap();
        assert_eq!(ogon_to_module(&text).unwrap(), module);
        let f = &restored.functions[0];
        match &f.insts[0] {
            Inst::Const { value, .. } => assert_eq!(value.to_bits(), (-0.0f32).to_bits()),
            other => panic!("unexpected inst: {other:?}"),
        }
    }

    #[test]
    fn export_is_deterministic_and_canonical() {
        let module = ga_module();
        let first = module_to_ogon(&module).unwrap();
        let second = module_to_ogon(&module).unwrap();
        assert_eq!(first, second);
        assert!(first.starts_with("#!ogon version 1.0\n"));
        assert!(first.contains("@Module module"));
        assert!(first.contains("@Function fn_0"));
        assert!(first.contains("@Inst fn_0_inst_1"));
        assert!(first.contains("@Signature sig_0"));
        assert!(first.contains("@GaType gatype_0"));
        assert!(first.contains("ssa_use"));
        let doc = module_to_document(&module).unwrap();
        let second_doc = module_to_document(&module).unwrap();
        assert_eq!(doc, second_doc);
        let node_types: Vec<&str> = doc
            .graph
            .nodes
            .iter()
            .map(|n| n.type_name.as_str())
            .collect();
        assert_eq!(
            node_types,
            vec![
                "Module",
                "Function",
                "Inst",
                "Inst",
                "Inst",
                "Signature",
                "GaType"
            ]
        );
        let edge_types: Vec<&str> = doc
            .graph
            .edges
            .iter()
            .map(|e| e.forward_type.as_str())
            .collect();
        assert_eq!(
            edge_types,
            vec![
                "contains",
                "has_signature",
                "has_type",
                "has_type",
                "has_type",
                "param",
                "param",
                "ssa_use",
                "ssa_use",
                "ssa_use"
            ]
        );
    }

    #[test]
    fn multiple_functions_and_shared_types_roundtrip() {
        let ty = pga_type();
        let f1 = Function::new(
            "a",
            vec![Value(0)],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(0),
                rhs: Value(0),
            }],
            Some(Value(1)),
        );
        let f2 = Function::new(
            "b",
            vec![Value(0)],
            vec![Inst::Sandwich {
                dst: Value(1),
                ty,
                m: Value(0),
                a: Value(0),
            }],
            None,
        );
        let module = Module::new(vec![f1, f2]);
        let doc = module_to_document(&module).unwrap();
        assert_eq!(document_to_module(&doc).unwrap(), module);
        // Only one Signature and one GaType node are shared.
        assert_eq!(
            doc.graph
                .nodes
                .iter()
                .filter(|n| n.type_name == "Signature")
                .count(),
            1
        );
        assert_eq!(
            doc.graph
                .nodes
                .iter()
                .filter(|n| n.type_name == "GaType")
                .count(),
            1
        );
    }

    #[test]
    fn import_accepts_reordered_nodes_and_edges() {
        let module = ga_module();
        let mut doc = module_to_document(&module).unwrap();
        doc.graph.nodes.reverse();
        doc.graph.edges.reverse();
        assert_eq!(document_to_module(&doc).unwrap(), module);
    }

    #[test]
    fn import_accepts_russian_instruction_alias() {
        let module = ga_module();
        let doc = module_to_document(&module).unwrap();
        let text = doc.to_ogon().unwrap();
        let patched = text.replace("op=\"GeomMul\"", "op=\"геомумн\"");
        assert_ne!(patched, text);
        assert_eq!(ogon_to_module(&patched).unwrap(), module);
    }

    #[test]
    fn rejects_invalid_input_module() {
        let bad = Module::new(vec![Function::new(
            "bad",
            vec![],
            vec![Inst::Const {
                dst: Value(1),
                value: f32::NAN,
            }],
            None,
        )]);
        assert!(matches!(
            module_to_document(&bad),
            Err(OgonBridgeError::Ir(IrError::NonFinite { .. }))
        ));
    }

    #[test]
    fn rejects_wrong_metadata() {
        let module = ga_module();
        let mut doc = module_to_document(&module).unwrap();
        doc.metadata.custom.remove("format");
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::UnsupportedDocument { .. })
        ));
        let mut doc = module_to_document(&module).unwrap();
        doc.metadata.version = Some("2.0".to_string());
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::UnsupportedDocument { .. })
        ));
        let mut doc = module_to_document(&module).unwrap();
        doc.graph.tables.clear();
        doc.graph
            .data_blocks
            .insert("x".to_string(), OgonValue::Object(BTreeMap::new()));
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::UnsupportedDocument { .. })
        ));
    }

    #[test]
    fn rejects_missing_and_duplicate_nodes() {
        let module = ga_module();
        let mut doc = module_to_document(&module).unwrap();
        doc.graph.nodes.retain(|n| n.type_name != "Module");
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::MissingNode { .. })
        ));
        let mut doc = module_to_document(&module).unwrap();
        doc.graph.nodes.push(OgonNode::new("Unknown", "u0"));
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::UnsupportedDocument { .. })
        ));
        let mut doc = module_to_document(&module).unwrap();
        let clone = doc.graph.nodes[0].clone();
        doc.graph.nodes.push(clone);
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::DuplicateNode { .. })
        ));
    }

    #[test]
    fn rejects_unknown_and_bad_attributes() {
        let module = scalar_module();
        let mut doc = module_to_document(&module).unwrap();
        if let Some(node) = doc.graph.nodes.iter_mut().find(|n| n.id == "fn_0_inst_0") {
            node.attributes
                .insert("weird".to_string(), OgonValue::Int(1));
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidAttribute { .. })
        ));
        let mut doc = module_to_document(&module).unwrap();
        if let Some(node) = doc.graph.nodes.iter_mut().find(|n| n.id == "fn_0_inst_0") {
            node.attributes
                .insert("value".to_string(), OgonValue::String("x".to_string()));
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidAttribute { .. })
        ));
        let ga = ga_module();
        let mut doc = module_to_document(&ga).unwrap();
        if let Some(node) = doc.graph.nodes.iter_mut().find(|n| n.id == "gatype_0") {
            node.attributes
                .insert("mask".to_string(), OgonValue::String("0x1".to_string()));
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidAttribute { .. })
        ));
    }

    #[test]
    fn rejects_non_finite_and_inexact_float() {
        let module = scalar_module();
        let mut doc = module_to_document(&module).unwrap();
        if let Some(node) = doc.graph.nodes.iter_mut().find(|n| n.id == "fn_0_inst_0") {
            node.attributes
                .insert("value".to_string(), OgonValue::Float(f64::NAN));
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidFloat { .. })
        ));
        let mut doc = module_to_document(&module).unwrap();
        if let Some(node) = doc.graph.nodes.iter_mut().find(|n| n.id == "fn_0_inst_0") {
            node.attributes
                .insert("value".to_string(), OgonValue::Float(0.1));
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidFloat { .. })
        ));
    }

    #[test]
    fn rejects_broken_edges() {
        let module = ga_module();
        // Missing ssa_use edge for one instruction.
        let mut doc = module_to_document(&module).unwrap();
        let idx = doc
            .graph
            .edges
            .iter()
            .position(|e| e.forward_type == "ssa_use")
            .unwrap();
        doc.graph.edges.remove(idx);
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidNode { .. })
        ));
        // Duplicate param edge.
        let mut doc = module_to_document(&module).unwrap();
        let edge = doc
            .graph
            .edges
            .iter()
            .find(|e| e.forward_type == "param")
            .cloned()
            .unwrap();
        doc.graph.edges.push(edge);
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidEdge { .. })
        ));
        // Wrong edge type.
        let mut doc = module_to_document(&module).unwrap();
        if let Some(edge) = doc.graph.edges.first_mut() {
            edge.forward_type = "mystery".to_string();
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidEdge { .. })
        ));
        // Missing has_type edge for GA instruction.
        let mut doc = module_to_document(&module).unwrap();
        let idx = doc
            .graph
            .edges
            .iter()
            .position(|e| e.forward_type == "has_type")
            .unwrap();
        doc.graph.edges.remove(idx);
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidNode { .. })
        ));
    }

    #[test]
    fn rejects_missing_contains_and_ret_edges() {
        let module = ga_module();
        let mut doc = module_to_document(&module).unwrap();
        let idx = doc
            .graph
            .edges
            .iter()
            .position(|e| e.forward_type == "contains")
            .unwrap();
        doc.graph.edges.remove(idx);
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidNode { .. })
        ));
        let scalar = scalar_module();
        let mut doc = module_to_document(&scalar).unwrap();
        let idx = doc
            .graph
            .edges
            .iter()
            .position(|e| e.forward_type == "ret")
            .unwrap();
        doc.graph.edges.remove(idx);
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidNode { .. })
        ));
    }

    #[test]
    fn rejects_unused_signature_and_gatype() {
        let module = ga_module();
        let mut doc = module_to_document(&module).unwrap();
        let sig_node = doc
            .graph
            .nodes
            .iter()
            .find(|n| n.type_name == "Signature")
            .cloned()
            .unwrap();
        doc.graph
            .nodes
            .push(sig_node.clone().with_attribute("index", OgonValue::Int(1)));
        // Duplicate id gatype/sig will be duplicate node? we need unique id.
        if let Some(node) = doc.graph.nodes.last_mut() {
            node.id = "sig_1".to_string();
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidNode { .. } | OgonBridgeError::UnsupportedDocument { .. })
        ));
    }

    #[test]
    fn roundtrip_empty_module_and_max_mask_boundaries() {
        let empty = Module::new(vec![]);
        let empty_doc = module_to_document(&empty).unwrap();
        assert_eq!(document_to_module(&empty_doc).unwrap(), empty);
        assert_eq!(
            ogon_to_module(&module_to_ogon(&empty).unwrap()).unwrap(),
            empty
        );
        let dim6 = GaType {
            sig: Signature::new(6, 0, 0).unwrap(),
            mask: BladeMask::full(6).unwrap(),
        };
        let f = Function::new(
            "max",
            vec![Value(0)],
            vec![Inst::Exp {
                dst: Value(1),
                ty: dim6,
                src: Value(0),
            }],
            Some(Value(1)),
        );
        let module = Module::new(vec![f]);
        let text = module_to_ogon(&module).unwrap();
        assert!(text.contains("0xffffffffffffffff"));
        assert_eq!(ogon_to_module(&text).unwrap(), module);
    }

    #[test]
    fn rejects_invalid_mask_and_orphan_inst() {
        let module = ga_module();
        let mut doc = module_to_document(&module).unwrap();
        if let Some(node) = doc.graph.nodes.iter_mut().find(|n| n.id == "gatype_0") {
            node.attributes.insert(
                "mask".to_string(),
                OgonValue::String("0x000000000001ffff".to_string()),
            );
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::Ir(IrError::InvalidMask { .. }))
        ));
        let mut doc = module_to_document(&module).unwrap();
        let orphan_id = "fn_9_inst_0";
        let orphan = OgonNode::new("Inst", orphan_id)
            .with_attribute("function", OgonValue::Int(9))
            .with_attribute("index", OgonValue::Int(0))
            .with_attribute("op", OgonValue::String("Const".to_string()))
            .with_attribute("dst", OgonValue::Int(99))
            .with_attribute("value", OgonValue::Float(1.0));
        doc.graph.nodes.push(orphan);
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::InvalidNode { .. })
        ));
    }

    #[test]
    fn bridge_node_limit_is_enforced() {
        let module = Module::new(vec![]);
        let mut doc = module_to_document(&module).unwrap();
        let filler = OgonNode::new("Unknown", "x");
        while doc.graph.nodes.len() <= MAX_BRIDGE_NODES {
            doc.graph.nodes.push(filler.clone());
        }
        assert!(matches!(
            document_to_module(&doc),
            Err(OgonBridgeError::LimitExceeded {
                what: "bridge node count",
                ..
            })
        ));
    }

    #[test]
    fn bridge_error_localization() {
        let err = OgonBridgeError::LimitExceeded {
            what: "bridge node count",
            value: 5,
            max: 4,
        };
        let ru = err.localized(BackendLocale::Ru);
        let en = err.localized(BackendLocale::En);
        assert!(ru.contains("число узлов моста"));
        assert!(en.contains("bridge node count"));
        assert_eq!(err.variant_key(), "LimitExceeded");
        let err = OgonBridgeError::Ir(IrError::NonFinite { value: 1.0 });
        assert!(err.localized(BackendLocale::En).contains("IR error"));
        assert!(err.localized(BackendLocale::Ru).contains("ошибка IR"));
    }

    fn new_ops_module() -> Module {
        let ty = GaType {
            sig: Signature::new(3, 0, 1).unwrap(),
            mask: BladeMask::full(4).unwrap(),
        };
        Module::new(vec![Function::new(
            "mv_ops",
            vec![Value(0), Value(1), Value(2)],
            vec![
                Inst::GaAdd {
                    dst: Value(3),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::GaSub {
                    dst: Value(4),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::GaScale {
                    dst: Value(5),
                    ty,
                    src: Value(3),
                    scalar: Value(2),
                },
                Inst::Reverse {
                    dst: Value(6),
                    ty,
                    src: Value(5),
                },
                Inst::GradeProject {
                    dst: Value(7),
                    ty,
                    src: Value(6),
                    grade: 0,
                },
                Inst::Wedge {
                    dst: Value(8),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::LeftContraction {
                    dst: Value(9),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
            ],
            Some(Value(7)),
        )])
    }

    #[test]
    fn new_ops_roundtrip_and_determinism() {
        let module = new_ops_module();
        let text1 = module_to_ogon(&module).unwrap();
        let text2 = module_to_ogon(&module).unwrap();
        assert_eq!(text1, text2, "OGON export must be deterministic");
        let parsed = ogon_to_module(&text1).unwrap();
        assert_eq!(parsed, module);
        let text3 = module_to_ogon(&parsed).unwrap();
        assert_eq!(text1, text3);
    }

    #[test]
    fn new_ops_alias_and_error_paths() {
        let module = new_ops_module();
        let mut doc = module_to_document(&module).unwrap();
        for node in &mut doc.graph.nodes {
            if node.id == "fn_0_inst_0" {
                node.attributes
                    .insert("op".to_string(), OgonValue::String("ga-add".to_string()));
            }
            if node.id == "fn_0_inst_6" {
                node.attributes
                    .insert("op".to_string(), OgonValue::String("inner".to_string()));
            }
        }
        let parsed = document_to_module(&doc).unwrap();
        assert_eq!(parsed, module);

        let mut bad = module_to_document(&module).unwrap();
        for node in &mut bad.graph.nodes {
            if node.id == "fn_0_inst_0" {
                node.attributes
                    .insert("op".to_string(), OgonValue::String("NopeOp".to_string()));
            }
        }
        let err = document_to_module(&bad).unwrap_err();
        assert!(matches!(err, OgonBridgeError::InvalidAttribute { .. }));

        let mut bad_grade = module_to_document(&module).unwrap();
        for node in &mut bad_grade.graph.nodes {
            if node.id == "fn_0_inst_4" {
                node.attributes
                    .insert("grade".to_string(), OgonValue::Int(9));
            }
        }
        let err = document_to_module(&bad_grade).unwrap_err();
        assert!(matches!(
            err,
            OgonBridgeError::Ir(IrError::InvalidGrade { .. })
        ));
    }

    #[test]
    fn benchmark_smoke_bridge_is_deterministic() {
        let module = ga_module();
        let mut previous = String::new();
        for _ in 0..200 {
            let text = module_to_ogon(&module).unwrap();
            if !previous.is_empty() {
                assert_eq!(previous, text);
            }
            previous = text;
        }
    }
}
