import os
import warnings

# Strip HTTP(S) proxy from this process by default. This is an A-share fork —
# every data source (Tushare, AKShare/东财, DeepSeek) is a mainland-China
# service that must be reached DIRECTLY. A local proxy (e.g. Clash 127.0.0.1:7890)
# routed through it causes intermittent RemoteDisconnected / rate-limit cascades
# that masquerade as "vendor down" (debugged 2026-05-30: server inherited the
# shell's HTTP_PROXY, every akshare/tushare call flapped under concurrency).
# Set TRADINGAGENTS_KEEP_PROXY=1 to opt out (e.g. when routing US-market
# vendors yfinance/alpha_vantage through a proxy to reach overseas APIs).
if os.environ.get("TRADINGAGENTS_KEEP_PROXY", "0") != "1":
    for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(_pk, None)

# Load .env files at package import so DEFAULT_CONFIG's env-var overlay
# (and every llm_clients consumer) sees the user's keys regardless of
# which entry point started the process. find_dotenv(usecwd=True) walks
# from the CWD, so the installed `tradingagents` console script picks up
# the project's .env instead of stepping up from site-packages.
# load_dotenv defaults to override=False, so it never clobbers values
# the caller has already exported.
try:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    load_dotenv(find_dotenv(".env.enterprise", usecwd=True), override=False)
except ImportError:
    pass

# langchain-core 1.3.3 calls surface_langchain_deprecation_warnings() in
# its own __init__, which prepends default-action filters for its
# subclassed warning categories. To suppress a specific warning we must
# install our filter AFTER langchain-core has installed its own, so import
# it first. The package is a guaranteed transitive dep via langgraph.
try:
    import langchain_core  # noqa: F401
except ImportError:
    pass

# langgraph-checkpoint 4.0.3 calls Reviver() at module load without an
# explicit allowed_objects, which triggers a noisy pending-deprecation
# warning from langchain-core 1.3.3 on every interpreter start. The fix
# is already merged upstream (langchain-ai/langgraph#7743, 2026-05-08)
# and will arrive in the next langgraph-checkpoint release. Remove this
# block (and the langchain_core preload above) when we bump past it.
warnings.filterwarnings(
    "ignore",
    message=r"The default value of `allowed_objects`.*",
    category=PendingDeprecationWarning,
)
