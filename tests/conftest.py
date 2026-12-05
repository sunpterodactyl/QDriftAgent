import os
import tempfile

# Keep test runs and the Gemini cache out of the real runs/ folder.
_tmp = tempfile.mkdtemp(prefix="qdrift-test-")
os.environ["RUNS_DIR"] = _tmp
os.environ["AGENT_CACHE_PATH"] = os.path.join(_tmp, "cache.json.gz")
