"""Prepare a disposable checkout for the inference_after_write_timeout NPU test.

From the product checkout, create a separate worktree at the revision being tested:
  git worktree add --detach ../flm-padded HEAD
  python src/test/http_session/padded_fixture.py ../flm-padded/src/server/server.cpp
Build flm normally in that worktree. Serve a loaded model on 127.0.0.1 with
--write-timeout 1, then run with FLM_TEST_PADDED_STREAM=1 in the client's environment:
  python src/test/openai_api_test/test_connections.py MODEL -k inference_after_write_timeout

The fixture marks the response and enlarges the first chunk once per process;
the socket, deadline, cancellation and inference code are unchanged.
"""
import argparse
from pathlib import Path


def padded_transport(source: str) -> str:
    header = 'headers += "Connection: close\\r\\n";'
    chunk = '    if (!chunk_content.empty()) {'
    declaration = 'const std::string chunk_content ='
    if any(source.count(marker) != 1 for marker in (header, chunk, declaration)):
        raise ValueError("unexpected transport source; check the fixture against this revision")
    return (source.replace(header, header + '\n        headers += "X-FLM-Test-Padded-Stream: 1\\r\\n";')
            .replace(declaration, 'std::string chunk_content =')
            .replace(chunk, '    static std::atomic<bool> first{true};\n'
                     "    if (first.exchange(false)) chunk_content.append(8 * 1024 * 1024, ' ');\n" + chunk))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    destination = parser.parse_args().destination.resolve()
    original = Path(__file__).resolve().parents[2] / 'server/server.cpp'
    if destination == original or destination.read_bytes() != original.read_bytes():
        parser.error('destination must be an identical copy in a separate checkout')
    destination.write_text(padded_transport(original.read_text(encoding='utf-8')), encoding='utf-8')
