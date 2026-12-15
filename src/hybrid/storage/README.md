# Experimental FFN storage (host only)

Run the [standalone suite](../core/README.md). The default `hybrid.storage.*`
tests use fixed descriptors and a mock buffer owner. For the actual GGUF
reader test, configure a separate build with `-DHYBRID_STORAGE_GGUF=ON`,
`-DGGML_INCLUDE_DIR=<ggml/include>` and `-DGGML_BASE_LIBRARY=<ggml-base library>`.
Use matching headers and binaries (tested with llama.cpp `eb25b7263`); put the
runtime library on the loader path. The test writes its own small fixture.

`inspect` checks the fixed inventory (layers 0, 8 and 32 for the target),
not the executability of each layer. Only layer 8 matches the replay profile.
The caller must verify the directory digest and payload identity, keep the
source stable and provide full absolute reads into the final allocation.
`open_weights` supplies weights only; it does not run a model or authenticate
files. A diagnostic row is not an executable region. Full text is unsupported.

A single driver owns the service. Keep the memory handle until all leases have
drained and been released. Treat read-only views as immutable, including when
using the mutable v1 lookup API. Budget and duplicate checks cover explicit
buffer sizes, declared temporary charges and disclosed weight views, not host
allocator overhead, hidden caches, OS pages or physical device residency.
