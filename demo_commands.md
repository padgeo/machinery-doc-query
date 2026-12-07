RUST_LOG=error ./target/release/machinery-doc-query ingest --input-dir ../machinery-doc-query/.claude/demo/demo-manuals --recreate-collection

./target/release/machinery-doc-query query "How do I clean the filter system of the dishwasher?"

RUST_LOG=error ./target/release/machinery-doc-query ingest --input-dir ../machinery-doc-query/.claude/demo/demo-incidents-v2

./target/release/machinery-doc-query query "How do I clean the filter system of the dishwasher?"
