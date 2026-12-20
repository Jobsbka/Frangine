use threetone::{Graph, Node};

fn main() {
    let mut graph = Graph::new();
    match graph.add_node(Node::new("engine", Vec::new(), Vec::new())) {
        Ok(id) => println!("3tone Rust engine foundation ready (node {})", id.get()),
        Err(error) => {
            eprintln!("failed to initialize engine: {error}");
            std::process::exit(1);
        }
    }
}
