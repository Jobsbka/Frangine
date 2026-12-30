//! Graph baking: evaluate an upstream subgraph to a texture or mesh asset, persist it,
//! and replace the subgraph with a single `AssetNode` while preserving downstream edges.
//!
//! Ported from the legacy `core/baking.cpp` pipeline with transactional validation:
//! dependency collection, execution, asset serialization, node rewiring, and cleanup of
//! nodes that are no longer referenced outside the baked subgraph.

use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::assets::{AssetError, AssetManager};
use crate::nodes::{register_asset_kernels, register_core_kernels};
use crate::runtime::{ExecutionError, Executor, Value};
use crate::{Connection, Graph, GraphError, Node, NodeId};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AssetKind {
    Texture,
    Mesh,
}

impl AssetKind {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "texture" => Some(Self::Texture),
            "mesh" => Some(Self::Mesh),
            _ => None,
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Texture => "texture",
            Self::Mesh => "mesh",
        }
    }
}

#[derive(Debug)]
pub enum BakeError {
    Graph(GraphError),
    Execution(ExecutionError),
    Asset(AssetError),
    EmptySubgraph,
    NoOutput,
    UnexpectedAssetType {
        expected: AssetKind,
        actual: &'static str,
    },
}
impl fmt::Display for BakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "bake graph error: {error}"),
            Self::Execution(error) => write!(f, "bake execution error: {error}"),
            Self::Asset(error) => write!(f, "bake asset error: {error}"),
            Self::EmptySubgraph => f.write_str("bake subgraph: no nodes found"),
            Self::NoOutput => f.write_str("bake subgraph produced no output"),
            Self::UnexpectedAssetType { expected, actual } => write!(
                f,
                "bake subgraph produced {actual}, expected {}",
                expected.name()
            ),
        }
    }
}
impl std::error::Error for BakeError {}
impl From<GraphError> for BakeError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}
impl From<ExecutionError> for BakeError {
    fn from(value: ExecutionError) -> Self {
        Self::Execution(value)
    }
}
impl From<AssetError> for BakeError {
    fn from(value: AssetError) -> Self {
        Self::Asset(value)
    }
}

/// Return the root and all transitive upstream dependencies in deterministic
/// topological order (dependencies first), matching the legacy `collectDependencies`.
pub fn collect_dependencies(graph: &Graph, root_id: NodeId) -> Result<Vec<NodeId>, GraphError> {
    let selected = graph.upstream(&[root_id])?;
    let order = graph.topological_order()?;
    Ok(order
        .into_iter()
        .filter(|id| selected.contains(id))
        .collect())
}

/// Bake `root_id` and its dependencies into `asset_path` and replace the subgraph with a
/// new `AssetNode`. Built-in core kernels and the filesystem `AssetNode` kernel are
/// available; use [`bake_subgraph_with`] to register additional node kinds first.
pub fn bake_subgraph(
    graph: &mut Graph,
    root_id: NodeId,
    asset_path: &Path,
    asset_kind: AssetKind,
    manager: &Arc<AssetManager>,
) -> Result<NodeId, BakeError> {
    bake_subgraph_with(graph, root_id, asset_path, asset_kind, manager, |_| {})
}

/// Like [`bake_subgraph`], but lets the caller register custom kernels (for example a
/// procedural texture or mesh generator) on the executor before evaluation.
///
/// Graph mutations are transactional: the graph is updated only after the baked asset
/// is written and all rewiring/removal steps succeed. On error, the graph remains
/// unchanged.
pub fn bake_subgraph_with<F>(
    graph: &mut Graph,
    root_id: NodeId,
    asset_path: &Path,
    asset_kind: AssetKind,
    manager: &Arc<AssetManager>,
    configure: F,
) -> Result<NodeId, BakeError>
where
    F: FnOnce(&mut Executor<'_>),
{
    let subgraph = collect_dependencies(graph, root_id)?;
    if subgraph.is_empty() {
        return Err(BakeError::EmptySubgraph);
    }
    validate_rewire(graph, root_id, asset_kind)?;

    let result = {
        let mut executor = Executor::new(graph);
        register_core_kernels(&mut executor);
        register_asset_kernels(&mut executor, Arc::clone(manager));
        configure(&mut executor);
        let outputs = executor.run_to(&[root_id])?;
        outputs
            .get(&root_id)
            .and_then(|values| values.first())
            .cloned()
            .ok_or(BakeError::NoOutput)?
    };

    match (asset_kind, &result) {
        (AssetKind::Texture, Value::Texture(texture)) => {
            manager.save_texture(asset_path, (**texture).clone())?;
        }
        (AssetKind::Mesh, Value::Mesh(mesh)) => {
            manager.save_mesh(asset_path, (**mesh).clone())?;
        }
        (expected, other) => {
            return Err(BakeError::UnexpectedAssetType {
                expected,
                actual: other.type_name(),
            });
        }
    }

    let mut new_graph = graph.clone();
    let asset_node = || {
        let mut node = Node::new("AssetNode", Vec::new(), vec![asset_kind.name().to_owned()]);
        node.set_parameter(
            "path",
            Value::Text(asset_path.to_string_lossy().into_owned()),
        );
        node.set_parameter("assetType", Value::Text(asset_kind.name().to_owned()));
        node
    };
    let asset_id = new_graph.add_node(asset_node())?;

    let outgoing = new_graph
        .connections()
        .filter(|connection| connection.source == root_id)
        .copied()
        .collect::<Vec<_>>();
    for connection in outgoing {
        new_graph.disconnect(connection);
        new_graph.connect(Connection {
            source: asset_id,
            source_port: 0,
            destination: connection.destination,
            destination_port: connection.destination_port,
        })?;
    }

    let subgraph_set = subgraph.iter().copied().collect::<BTreeSet<_>>();
    for id in subgraph {
        let used_outside = new_graph.connections().any(|connection| {
            connection.source == id && !subgraph_set.contains(&connection.destination)
        });
        if !used_outside {
            let _ = new_graph.remove_node(id);
        }
    }

    *graph = new_graph;
    Ok(asset_id)
}

fn validate_rewire(
    graph: &Graph,
    root_id: NodeId,
    asset_kind: AssetKind,
) -> Result<(), GraphError> {
    let expected = asset_kind.name();
    for connection in graph
        .connections()
        .filter(|connection| connection.source == root_id)
    {
        let destination = graph
            .node(connection.destination)
            .ok_or(GraphError::UnknownNode(connection.destination))?;
        let input_type = destination
            .input_types()
            .get(connection.destination_port as usize)
            .ok_or(GraphError::InvalidPort {
                node: connection.destination,
                port: connection.destination_port,
            })?;
        if input_type != expected {
            return Err(GraphError::PortTypeMismatch {
                source: expected.to_owned(),
                destination: input_type.clone(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{MeshAsset, TextureAsset, Vertex3};
    use crate::{Node, Value};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn temp_path(extension: &str) -> std::path::PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "threetone-bake-{}-{id}.{extension}",
            std::process::id()
        ))
    }

    fn texture_bytes() -> Vec<u8> {
        vec![1, 2, 3, 4, 5, 6, 7, 255]
    }

    fn texture() -> TextureAsset {
        TextureAsset::new(2, 1, texture_bytes()).unwrap()
    }

    #[test]
    fn collects_upstream_dependencies_in_topological_order() {
        let mut graph = Graph::new();
        let first = graph
            .add_node(Node::new("Source", vec![], vec!["texture".into()]))
            .unwrap();
        let second = graph
            .add_node(Node::new(
                "Transform",
                vec!["texture".into()],
                vec!["texture".into()],
            ))
            .unwrap();
        let unrelated = graph
            .add_node(Node::new("Other", vec![], vec!["number".into()]))
            .unwrap();
        graph
            .connect(Connection {
                source: first,
                source_port: 0,
                destination: second,
                destination_port: 0,
            })
            .unwrap();
        let deps = collect_dependencies(&graph, second).unwrap();
        assert_eq!(deps, vec![first, second]);
        assert!(!deps.contains(&unrelated));
        graph.remove_node(first).unwrap();
        assert!(matches!(
            collect_dependencies(&graph, first),
            Err(GraphError::UnknownNode(_))
        ));
    }

    #[test]
    fn bakes_texture_subgraph_replaces_nodes_and_persists_asset() {
        let path = temp_path("3tex");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let transform = graph
            .add_node(Node::new(
                "TextureTransform",
                vec!["texture".into()],
                vec!["texture".into()],
            ))
            .unwrap();
        let sink = graph
            .add_node(Node::new(
                "TextureSink",
                vec!["texture".into()],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: transform,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: transform,
                source_port: 0,
                destination: sink,
                destination_port: 0,
            })
            .unwrap();

        let expected = texture();
        let asset_id = bake_subgraph_with(
            &mut graph,
            transform,
            &path,
            AssetKind::Texture,
            &manager,
            |executor| {
                executor.register_kind("ProceduralTexture", |_: &[Value]| {
                    Ok(vec![Value::Texture(Arc::new(texture()))])
                });
                executor.register_kind("TextureTransform", |inputs: &[Value]| {
                    let [Value::Texture(texture)] = inputs else {
                        return Err("expected one texture".into());
                    };
                    Ok(vec![Value::Texture(Arc::clone(texture))])
                });
            },
        )
        .unwrap();

        // The baked asset is persisted and the new node loads it back.
        assert_eq!(manager.load_texture(&path).unwrap().as_ref(), &expected);
        assert!(graph.node(source).is_none());
        assert!(graph.node(transform).is_none());
        assert!(graph.node(sink).is_some());
        let asset_node = graph.node(asset_id).unwrap();
        assert_eq!(asset_node.name(), "AssetNode");
        assert_eq!(
            asset_node.parameter("path"),
            Some(&Value::Text(path.to_string_lossy().into_owned()))
        );
        assert_eq!(
            asset_node.parameter("assetType"),
            Some(&Value::Text("texture".into()))
        );
        let incoming = graph
            .connections()
            .filter(|connection| connection.destination == sink)
            .collect::<Vec<_>>();
        assert_eq!(incoming.len(), 1);
        assert_eq!(incoming[0].source, asset_id);
        assert_eq!(incoming[0].source_port, 0);

        let mut executor = Executor::new(&graph);
        register_asset_kernels(&mut executor, Arc::clone(&manager));
        let outputs = executor.run_to(&[asset_id]).unwrap();
        assert!(matches!(
            &outputs[&asset_id][..],
            [Value::Texture(texture)] if texture.as_ref() == &expected
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bakes_mesh_and_keeps_shared_upstream_nodes() {
        let path = temp_path("3msh");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("ProceduralMesh", vec![], vec!["mesh".into()]))
            .unwrap();
        let transform = graph
            .add_node(Node::new(
                "MeshTransform",
                vec!["mesh".into()],
                vec!["mesh".into()],
            ))
            .unwrap();
        let baked_sink = graph
            .add_node(Node::new(
                "MeshSink",
                vec!["mesh".into()],
                vec!["number".into()],
            ))
            .unwrap();
        let shared_sink = graph
            .add_node(Node::new(
                "SharedSink",
                vec!["mesh".into()],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: transform,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: transform,
                source_port: 0,
                destination: baked_sink,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: shared_sink,
                destination_port: 0,
            })
            .unwrap();

        let mesh =
            MeshAsset::new(vec![Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0])], vec![0]).unwrap();
        let expected = mesh.clone();
        let asset_id = bake_subgraph_with(
            &mut graph,
            transform,
            &path,
            AssetKind::Mesh,
            &manager,
            |executor| {
                executor.register_kind("ProceduralMesh", move |_: &[Value]| {
                    Ok(vec![Value::Mesh(Arc::new(mesh.clone()))])
                });
                executor.register_kind("MeshTransform", |inputs: &[Value]| {
                    let [Value::Mesh(mesh)] = inputs else {
                        return Err("expected one mesh".into());
                    };
                    Ok(vec![Value::Mesh(Arc::clone(mesh))])
                });
            },
        )
        .unwrap();

        assert_eq!(manager.load_mesh(&path).unwrap().as_ref(), &expected);
        // The transform node is baked away, but the source is still used outside.
        assert!(graph.node(transform).is_none());
        assert!(graph.node(source).is_some());
        assert_eq!(
            graph
                .connections()
                .filter(|connection| connection.source == source)
                .count(),
            1
        );
        assert_eq!(
            graph
                .connections()
                .find(|connection| connection.destination == baked_sink)
                .map(|connection| connection.source),
            Some(asset_id)
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_wrong_asset_type_without_mutating_graph() {
        let path = temp_path("3tex");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let before = graph.to_json().unwrap();
        let error = bake_subgraph_with(
            &mut graph,
            source,
            &path,
            AssetKind::Mesh,
            &manager,
            |executor| {
                executor.register_kind("ProceduralTexture", |_: &[Value]| {
                    Ok(vec![Value::Texture(Arc::new(texture()))])
                });
            },
        );
        assert!(matches!(
            error,
            Err(BakeError::UnexpectedAssetType {
                expected: AssetKind::Mesh,
                actual: "texture"
            })
        ));
        assert_eq!(graph.to_json().unwrap(), before);
        assert!(!path.exists());
    }

    #[test]
    fn rejects_rewire_type_mismatch_before_evaluating() {
        let path = temp_path("3tex");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let texture_sink = graph
            .add_node(Node::new("TextureSink", vec!["texture".into()], vec![]))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: texture_sink,
                destination_port: 0,
            })
            .unwrap();
        let before = graph.to_json().unwrap();
        // Graph connections are type-checked, so a mismatch only arises when the requested
        // baked asset kind differs from the destination port type.
        let result = bake_subgraph_with(
            &mut graph,
            source,
            &path,
            AssetKind::Mesh,
            &manager,
            |executor| {
                executor.register_kind("ProceduralTexture", |_: &[Value]| {
                    Err("kernel must not run after validation failure".into())
                });
            },
        );
        assert!(matches!(
            result,
            Err(BakeError::Graph(GraphError::PortTypeMismatch { .. }))
        ));
        assert!(!path.exists());
        assert_eq!(graph.nodes().count(), 2);
        assert_eq!(graph.to_json().unwrap(), before);
    }

    #[test]
    fn rejects_execution_failure_without_mutating_graph() {
        let path = temp_path("3tex");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let sink = graph
            .add_node(Node::new("TextureSink", vec!["texture".into()], vec![]))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: sink,
                destination_port: 0,
            })
            .unwrap();
        let before = graph.to_json().unwrap();
        let result = bake_subgraph_with(
            &mut graph,
            source,
            &path,
            AssetKind::Texture,
            &manager,
            |executor| {
                executor.register_kind("ProceduralTexture", |_: &[Value]| Err("boom".into()));
            },
        );
        assert!(matches!(result, Err(BakeError::Execution(_))));
        assert_eq!(graph.to_json().unwrap(), before);
        assert!(!path.exists());
    }

    #[test]
    fn value_to_json_rejects_inline_assets() {
        let texture_value = Value::Texture(Arc::new(texture()));
        assert!(matches!(
            texture_value.to_json_value(),
            Err(crate::json::JsonError::UnsupportedValue("texture"))
        ));
        let mesh = MeshAsset::new(vec![], vec![]).unwrap();
        let mesh_value = Value::Mesh(Arc::new(mesh));
        assert!(matches!(
            mesh_value.to_json_value(),
            Err(crate::json::JsonError::UnsupportedValue("mesh"))
        ));
    }
}
