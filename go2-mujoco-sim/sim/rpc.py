"""Minimal server side of Unitree's DDS RPC, so the SDK's own clients
(SportClient, VideoClient, ...) talk to the simulator unchanged.

  rt/api/<service>/request   unitree_api Request_   client -> sim
  rt/api/<service>/response  unitree_api Response_  sim -> client

unitree_sdk2py.rpc.Server is deliberately not used:
  * it builds its own ChannelFactory participant and worker threads, while the
    physics here is single-threaded and must only be touched from the main loop;
  * its binary-handler registration is broken: `__apiBinarySet = {}` is a dict,
    and `_RegistBinaryHandler` calls `.add()` on it -- so VideoClient's binary
    GetImageSample could never be served by it.

Requests are taken from `pump()`, which the main loop calls once per physics
step, so a handler runs at most one step (2 ms) after the request arrives. The
SDK client times out after 1 s. A handler with slow work (rendering a camera
frame) returns a `Deferred` instead of the answer and finishes the work off the
physics thread; the reply goes out from whichever thread completes it.
"""
import json
import threading

from cyclonedds.core import Qos, Policy
from cyclonedds.util import duration
from cyclonedds.topic import Topic
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader

from go2_dds import take
from unitree_sdk2py.idl.unitree_api.msg.dds_ import (
    Request_, Response_, ResponseHeader_, ResponseStatus_)

# rpc/internal.py in unitree_sdk2py
RPC_OK = 0
RPC_API_ID_INTERNAL_API_VERSION = 1
RPC_ERR_SERVER_INTERNAL = 3202
RPC_ERR_SERVER_API_NOT_IMPL = 3203
RPC_ERR_SERVER_API_PARAMETER = 3204

# The SDK creates its channels with default QoS, i.e. a RELIABLE writer. A
# reliable writer matches readers of either kind, so responses go out reliable.
_QOS = Qos(Policy.Reliability.Reliable(duration(milliseconds=100)),
           Policy.History.KeepLast(32))


class Deferred:
    """An answer that is not ready yet. The handler returns it; whoever does the
    work calls set(code, payload) later, from any thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._value = None
        self._then = None

    def set(self, code, payload):
        with self._lock:
            self._value, then = (code, payload), self._then
        if then:
            then(code, payload)

    def then(self, fn):
        with self._lock:
            value = self._value
            if value is None:
                self._then = fn
        if value is not None:
            fn(*value)


class RpcServer:
    """One RPC service. `handlers` maps api_id -> fn(params: dict) -> (code, payload).

    payload is a str (goes to Response_.data) or bytes (goes to Response_.binary).
    A handler raising ValueError answers RPC_ERR_SERVER_API_PARAMETER.
    """

    def __init__(self, dp, service, version, handlers):
        self.service = service
        self.version = version
        self.handlers = handlers
        self.reader = DataReader(dp, Topic(dp, f"rt/api/{service}/request", Request_), qos=_QOS)
        self.writer = DataWriter(dp, Topic(dp, f"rt/api/{service}/response", Response_), qos=_QOS)
        self.n_req = 0

    def pump(self):
        for req in take(self.reader, 32):
            self.n_req += 1
            result = self._dispatch(req)
            if req.header.policy.noreply:
                continue
            if isinstance(result, Deferred):
                result.then(lambda code, payload, req=req: self._reply(req, code, payload))
            else:
                self._reply(req, *result)

    def _reply(self, req, code, payload):
        data, binary = (payload, b"") if isinstance(payload, str) else ("", payload)
        self.writer.write(Response_(
            header=ResponseHeader_(identity=req.header.identity,
                                   status=ResponseStatus_(code=code)),
            data=data if code == RPC_OK else "",
            binary=list(binary) if code == RPC_OK else []))

    def _dispatch(self, req):
        api = req.header.identity.api_id
        if api == RPC_API_ID_INTERNAL_API_VERSION:
            return RPC_OK, self.version
        fn = self.handlers.get(api)
        if fn is None:
            return RPC_ERR_SERVER_API_NOT_IMPL, ""
        try:
            params = json.loads(req.parameter) if req.parameter else {}
            if not isinstance(params, dict):
                raise ValueError("parameter is not a JSON object")
            return fn(params)
        except (ValueError, TypeError, KeyError) as e:
            print(f"[rpc] {self.service} api {api}: bad parameter {req.parameter!r}: {e}", flush=True)
            return RPC_ERR_SERVER_API_PARAMETER, ""
        except Exception as e:
            print(f"[rpc] {self.service} api {api}: {e!r}", flush=True)
            return RPC_ERR_SERVER_INTERNAL, ""
