import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def text(value):
    return struct.pack("<Q", len(value)) + value.encode()


def shard(path, arch, index, names):
    fields = {"general.architecture": arch, "split.count": 2, "split.no": index,
              arch + ".embedding_length": 8, arch + ".block_count": 1}
    data = struct.pack("<4sIQQ", b"GGUF", 3, len(names), len(fields))
    for key, value in fields.items():
        data += text(key)
        data += struct.pack("<II", 4, value) if isinstance(value, int) else struct.pack("<I", 8) + text(value)
    for i, name in enumerate(names):
        data += text(name + ".weight") + struct.pack("<IQQIQ", 2, 8, 8, 0, 256 * i)
    path.write_bytes(data + bytes((-len(data)) % 32 + 256 * len(names)))


with tempfile.TemporaryDirectory(dir=".") as folder:
    first, second = [Path(folder) / f"model-{n:05}-of-00002.gguf" for n in (1, 2)]
    command = [str(Path(sys.argv[1]).resolve()), "--inspect", str(first.relative_to(Path.cwd()))]
    for arch, kind, tensors in [
        ("deepseek41", "compressed", ["attn_q_a", "attn_q_b", "attn_compressor_kv"]),
        ("ernie5_5", "mla", ["attn_q_a", "attn_q_b", "attn_kv_a_mqa"]),
        ("ernie55", "hca", ["attn_q_a", "attn_q_b"]),
        ("nemochonk", "recurrent", ["ssm_conv1d"]),
        ("muse-glimmer", "attention", ["attn_qkv"]),
    ]:
        shard(first, arch, 0, ["token_embd"])
        shard(second, arch, 1, ["blk.0." + name for name in tensors])
        result = json.loads(subprocess.check_output(command))
        assert result["arch"] == arch and result["attention"] == {kind: 1}
        assert result["files"] == 2 and result["tensors"] == len(tensors) + 1
        second.write_bytes(second.read_bytes()[:-1])
        failed = subprocess.run(command, capture_output=True)
        assert failed.returncode == 1 and b"Truncated" in failed.stderr
        shard(second, arch, 0, ["blk.0." + name for name in tensors])
        failed = subprocess.run(command, capture_output=True)
        assert failed.returncode == 1 and b"Unexpected GGUF part" in failed.stderr
        print(arch, "ok")

