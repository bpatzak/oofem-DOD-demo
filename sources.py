"""Input sources delivering current control values {channel: value}.

read() must be non-blocking and return the *latest* value, so the FE loop
never queues behind the experiment. A real device/socket source plugs in by
implementing the same interface. status() describes the source in one line,
which is shown on screen above the results.
"""
import collections
import http.client
import math
import re
import sys
import threading
import time
import urllib.parse


class Source:
    def __init__(self, channels):
        self.channels = list(channels)

    def read(self):
        raise NotImplementedError

    def status(self):
        """One line describing the source and its current state, shown on screen
        after the "input:" label.

        It may change over time (e.g. connection state or a measured value);
        the demo redraws the status text whenever it does.
        """
        return type(self).__name__

    def measured(self):
        """Forces measured on the specimen, {channel: force [N]}, or None.

        None means the source measures no force (synthetic inputs) or has no
        fresh measurement right now. Used by the autocalibration, which
        compares these forces with the simulated reactions.
        """
        return None

    def close(self):
        pass


class SineSource(Source):
    """Oscillates every channel between 0 and amp: amp*(1-cos(2*pi*t/period))/2."""

    def __init__(self, channels, amp=5.0, period=4.0):
        super().__init__(channels)
        self.amp, self.period, self.t0 = amp, period, time.perf_counter()

    def read(self):
        t = time.perf_counter() - self.t0
        v = 0.5 * self.amp * (1.0 - math.cos(2.0 * math.pi * t / self.period))
        return {c: v for c in self.channels}

    def status(self):
        return f"sine 0–{self.amp:g} mm, period {self.period:g} s"


class RampSource(Source):
    """Triangular ramp 0 -> amp -> 0 with given period."""

    def __init__(self, channels, amp=5.0, period=4.0):
        super().__init__(channels)
        self.amp, self.period, self.t0 = amp, period, time.perf_counter()

    def read(self):
        ph = ((time.perf_counter() - self.t0) / self.period) % 1.0
        v = self.amp * (2.0 * ph if ph < 0.5 else 2.0 * (1.0 - ph))
        return {c: v for c in self.channels}

    def status(self):
        return f"ramp 0–{self.amp:g}–0 mm, period {self.period:g} s"


class ManualSource(Source):
    """Value set externally, e.g. by a slider in the plot window (see renderers)."""

    def __init__(self, channels, amp=5.0, initial=0.0):
        super().__init__(channels)
        self.amp = amp
        self.values = {c: initial for c in self.channels}

    def set(self, channel, value):
        self.values[channel] = float(value)

    def read(self):
        return dict(self.values)

    def status(self):
        return f"manual slider 0–{self.amp:g} mm"


TELEMETRY_PORT = 8765
DEFAULT_TELEMETRY_URL = f"http://127.0.0.1:{TELEMETRY_PORT}/api/values"
DEFAULT_TELEMETRY_TIMEOUT = 0.75
DEFAULT_TELEMETRY_MAX_AGE = 1.0
DEFAULT_TELEMETRY_ERROR_THRESHOLD = 3


class _HTTPStatusError(Exception):
    """The remote HTTP server answered, but not with the expected status."""


class _PersistentHTTP:
    """One direct HTTP/1.1 connection, owned exclusively by the polling thread.

    HTTPConnection consumes complete responses before reusing a socket. A clean
    server-side close is handled automatically; failed sockets are discarded.
    No proxy, external dependencies, DNS discovery, or redirects are used.
    """

    def __init__(self, url, timeout):
        parts = urllib.parse.urlsplit(url)
        if (parts.scheme not in ('http', 'https') or not parts.hostname
                or parts.username is not None or parts.password is not None
                or parts.fragment):
            raise ValueError('Telemetry requires a direct HTTP(S) URL without credentials or fragment')
        port = parts.port or (443 if parts.scheme == 'https' else 80)
        host = parts.hostname
        self.address = f'[{host}]:{port}' if ':' in host else f'{host}:{port}'
        self.path = parts.path or '/'
        if parts.query:
            self.path += '?' + parts.query
        cls = http.client.HTTPSConnection if parts.scheme == 'https' else http.client.HTTPConnection
        self.conn = cls(host, port, timeout=timeout)

    def close(self):
        self.conn.close()

    def get(self):
        # Count successful HTTP exchanges that needed a newly opened socket.
        new_socket = self.conn.sock is None
        try:
            self.conn.request('GET', self.path, headers={
                'Accept': 'text/plain', 'Connection': 'keep-alive',
                'Cache-Control': 'no-cache', 'Accept-Encoding': 'identity',
            })
            with self.conn.getresponse() as resp:
                status = resp.status
                reason = resp.reason
                age_header = resp.getheader('X-Telemetry-Age-Ms')
                seq_header = resp.getheader('X-Telemetry-Sequence')
                # Read to EOF (framed by HTTP), but never allocate an unbounded
                # response. Large or incomplete bodies invalidate the socket.
                body = resp.read(257)
                if len(body) > 256:
                    raise ValueError('Telemetry response exceeds 256 bytes')
                if resp.length not in (None, 0):
                    raise http.client.IncompleteRead(body, resp.length)
                if not resp.isclosed():
                    # read(n) may have hit the limit exactly. Complete the
                    # framing before reuse; reject anything past the limit.
                    if resp.read(1):
                        raise ValueError('Telemetry response exceeds 256 bytes')
            return status, reason, body, age_header, seq_header, new_socket
        except (OSError, http.client.HTTPException, ValueError):
            self.close()
            raise


class TelemetrySource(Source):
    """Latest displacement/force from the Moira HTTP telemetry bridge.

    Persistent HTTP/1.1; independent polling thread; short bounded retry
    backoff; explicit no-data, transport, HTTP and protocol states. Last
    displacement is held on faults, while force is withheld from calibration.
    The optional server age header distinguishes publisher age from poll age.
    """

    # Accept the original 2-decimal format and higher-precision CSV variants.
    # Exactly two finite numeric fields; no extra columns, NaN or Inf.
    _NUMBER = r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?'
    VALUES_RE = re.compile(rf'({_NUMBER})\s*,\s*({_NUMBER})', re.ASCII)

    CONNECTING = 'connecting'
    OK = 'ok'
    NO_DATA = 'no_data'
    RETRYING = 'retrying'
    ERROR = 'error'
    HTTP_ERROR = 'http_error'
    PROTOCOL_ERROR = 'protocol_error'
    STALLED = 'stalled'  # derived locally when the worker/sample is too old
    CLOSED = 'closed'

    def __init__(self, channels, url=DEFAULT_TELEMETRY_URL, rate=15.0,
                 scale=1.0, timeout=DEFAULT_TELEMETRY_TIMEOUT,
                 max_age=DEFAULT_TELEMETRY_MAX_AGE,
                 error_threshold=DEFAULT_TELEMETRY_ERROR_THRESHOLD):
        super().__init__(channels)
        self.url = url
        self.rate = float(rate)
        self.scale = float(scale)
        self.timeout = float(timeout)
        self.max_age = float(max_age)
        self.error_threshold = int(error_threshold)
        if (not all(math.isfinite(v) and v > 0 for v in
                    (self.rate, self.timeout, self.max_age))
                or not math.isfinite(self.scale) or self.error_threshold < 1):
            raise ValueError('Invalid telemetry rate, timeout, max_age, scale or error_threshold')
        if self.max_age < 1.0 / self.rate:
            raise ValueError('Telemetry max_age must be at least one polling interval')
        self._transport = _PersistentHTTP(url, self.timeout)
        self.address = self._transport.address
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._disp = 0.0
        self._force = 0.0
        self._read_force = None
        self._read_valid_until = None
        self._state = self.CONNECTING
        self._since = time.monotonic()
        self._error = ''
        self._failures = 0
        self._transport_failures = 0
        self._n_ok = 0
        self._t_ok = collections.deque(maxlen=128)
        self._last_sample_at = None
        self._last_http_at = None
        self._sample_valid_until = None
        self._publisher_age_ms = None
        self._sequence = None
        self._counts = collections.Counter()
        self._last_rtt_ms = None
        self._max_rtt_ms = 0.0
        self._last_poll_at = None
        self._max_poll_gap_ms = 0.0
        self._last_error = None
        self._last_error_at = None
        self._thread = threading.Thread(target=self._run, name='telemetry', daemon=True)
        self._thread.start()

    @classmethod
    def parse(cls, text):
        m = cls.VALUES_RE.fullmatch(text.strip())
        if m is None:
            raise ValueError(f'invalid /api/values response {text[:40]!r}')
        disp, force = map(float, m.groups())
        if not (math.isfinite(disp) and math.isfinite(force)):
            raise ValueError('non-finite measurement')
        return disp, force

    @staticmethod
    def _log(msg):
        # Logging transitions only. Failure of a closed stderr must not kill
        # the receiver thread.
        try:
            print(f'[telemetry] {msg}', file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass

    def _set_state(self, state, error=''):
        if state != self._state:
            self._state, self._since = state, time.monotonic()
        self._error = error

    @staticmethod
    def _short_error(exc):
        return f'{type(exc).__name__}: {str(exc) or type(exc).__name__}'

    def _poll_once(self):
        t0 = time.monotonic()
        with self._lock:
            self._counts['requests'] += 1
            if self._last_poll_at is not None:
                self._max_poll_gap_ms = max(self._max_poll_gap_ms,
                                            (t0 - self._last_poll_at) * 1000)
            self._last_poll_at = t0
        status, reason, body, age_header, seq, new_socket = self._transport.get()
        now = time.monotonic()
        rtt = (now - t0) * 1000
        with self._lock:
            self._last_http_at = now
            self._last_rtt_ms = rtt
            self._max_rtt_ms = max(self._max_rtt_ms, rtt)
            self._counts['http_responses'] += 1
            self._counts[f'http_{status}'] += 1
            if new_socket:
                self._counts['new_connections_with_response'] += 1
        if status == 204:
            with self._lock:
                self._publisher_age_ms = None
                self._sequence = None
                self._sample_valid_until = None
                self._read_force = None
                self._read_valid_until = None
                self._failures = 0
                self._transport_failures = 0
                self._set_state(self.NO_DATA)
            return
        if status != 200:
            raise _HTTPStatusError(f'HTTP {status} {reason}')
        disp, force = self.parse(body.decode('ascii'))
        # Optional server metadata: a conservative upper bound on acquisition
        # age at receipt (server age plus full round-trip time). No clock sync.
        age = None
        if age_header is not None:
            age = float(age_header)
            if not math.isfinite(age) or age < 0:
                raise ValueError('invalid X-Telemetry-Age-Ms header')
            age += rtt
        if seq is not None:
            seq = int(seq)
            if seq < 0:
                raise ValueError('invalid X-Telemetry-Sequence header')
        with self._lock:
            self._failures = 0
            self._transport_failures = 0
            self._publisher_age_ms = age
            self._sequence = seq
            if age is not None and age >= self.max_age * 1000:
                self._counts['stale_samples'] += 1
                self._sample_valid_until = None
                self._read_force = None
                self._read_valid_until = None
                self._set_state(self.NO_DATA, 'publisher sample too old')
                return
            self._disp, self._force = disp, force
            self._n_ok += 1
            self._t_ok.append(now)
            self._last_sample_at = now
            # Without headers this measures poll freshness, not acquisition age.
            self._sample_valid_until = now + self.max_age - (age or 0) / 1000
            self._counts['valid_samples'] += 1
            self._set_state(self.OK)

    def _run(self):
        interval = 1.0 / self.rate
        next_tick = time.monotonic()
        logged_state = None
        logged_error_at = -float('inf')
        try:
            while not self._stop.is_set():
                try:
                    self._poll_once()
                except (OSError, http.client.HTTPException, ValueError, _HTTPStatusError) as exc:
                    now = time.monotonic()
                    short = self._short_error(exc)
                    if isinstance(exc, _HTTPStatusError):
                        kind = self.HTTP_ERROR
                    elif isinstance(exc, ValueError):  # includes UnicodeDecodeError
                        kind = self.PROTOCOL_ERROR
                    else:
                        kind = self.ERROR
                        self._transport.close()
                    with self._lock:
                        self._failures += 1
                        failures = self._failures
                        self._transport_failures = (self._transport_failures + 1 if kind == self.ERROR else 0)
                        self._counts[kind + '_count'] += 1
                        self._last_error = short
                        self._last_error_at = now
                        self._sample_valid_until = None
                        self._read_force = None
                        self._read_valid_until = None
                        state = (self.RETRYING if kind == self.ERROR and
                                 self._transport_failures < self.error_threshold else kind)
                        self._set_state(state, short)
                    # Fast first retry, bounded backoff during persistent outage.
                    # No 1-5 second unconditional sleep on a single TCP failure.
                    delay = min(1.0, 0.05 * (2 ** min(failures - 1, 5)))
                    if state != logged_state or now - logged_error_at >= 5.0:
                        self._log(f'{state}: {short} ({self.url}); retry in {delay:.2f} s; failures={failures}')
                        logged_state, logged_error_at = state, now
                    self._stop.wait(delay)
                    next_tick = time.monotonic()
                    continue

                with self._lock:
                    state, error = self._state, self._error
                if state != logged_state:
                    self._log('receiving data' if state == self.OK else
                              'no fresh data from the machine' + (f': {error}' if error else ''))
                    logged_state = state
                # Fixed rate, skip missed deadlines instead of catching up.
                next_tick += interval
                now = time.monotonic()
                if next_tick < now:
                    next_tick += (math.floor((now - next_tick) / interval) + 1) * interval
                self._stop.wait(max(0.0, next_tick - now))
        finally:
            self._transport.close()
            with self._lock:
                self._sample_valid_until = None
                self._set_state(self.CLOSED)

    def _fresh_locked(self, now):
        return (self._state == self.OK and self._sample_valid_until is not None
                and now < self._sample_valid_until and not self._stop.is_set())

    def read(self):
        with self._lock:
            v = self.scale * self._disp
            fresh = self._fresh_locked(time.monotonic())
            # Keep force/displacement paired for the FEM step, never inject 0 N
            # on a missing sample. The final measured() call rechecks validity.
            self._read_force = self._force if fresh else None
            self._read_valid_until = self._sample_valid_until if fresh else None
        return {c: v for c in self.channels}

    def measured(self):
        with self._lock:
            now = time.monotonic()
            f = self._read_force if (self._fresh_locked(now) and
                self._read_valid_until is not None and now < self._read_valid_until) else None
        return None if f is None else {c: f for c in self.channels}

    def diagnostics(self):
        """Cheap snapshot; can be used in a probe without importing OOFEM."""
        now = time.monotonic()
        with self._lock:
            state = self._state
            if state == self.OK and not self._fresh_locked(now):
                state = self.STALLED
            def age_ms(t):
                return None if t is None else round(max(0.0, now - t) * 1000, 3)
            return dict(state=state, worker_state=self._state,
                        state_age_s=max(0.0, now - self._since),
                        error=self._error, last_error=self._last_error,
                        last_error_age_ms=age_ms(self._last_error_at),
                        consecutive_failures=self._failures,
                        consecutive_transport_failures=self._transport_failures,
                        fresh=self._fresh_locked(now),
                        last_sample_age_ms=age_ms(self._last_sample_at),
                        last_http_age_ms=age_ms(self._last_http_at),
                        publisher_age_at_receipt_ms=self._publisher_age_ms,
                        sequence=self._sequence, valid_samples=self._n_ok,
                        force_N=self._force, displacement_mm=self._disp,
                        rtt_ms=self._last_rtt_ms, max_rtt_ms=self._max_rtt_ms,
                        max_poll_gap_ms=self._max_poll_gap_ms,
                        counts=dict(self._counts))

    def status(self):
        now = time.monotonic()
        with self._lock:
            state, since, error, n_ok, force = (self._state, self._since, self._error,
                                                self._n_ok, self._force)
            recent = [t for t in self._t_ok if now - t <= 2.0]
            fresh = self._fresh_locked(now)
            failures = self._transport_failures
            last_http = self._last_http_at
            if state == self.OK and not fresh:
                state = self.STALLED
        age = max(0.0, now - since)
        if state == self.OK:
            rate = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 else 0.0
            link = f'receiving, {rate:.0f} reads/s'
        elif state == self.NO_DATA:
            link = f'NO FRESH DATA from the machine for {age:.1f} s'
        elif state == self.RETRYING:
            link = f'retrying ({failures}: {error[:45]})'
        elif state == self.ERROR:
            link = f'NO CONNECTION ({error[:45]}) for {age:.1f} s'
        elif state in (self.HTTP_ERROR, self.PROTOCOL_ERROR):
            link = f'INVALID RESPONSE ({error[:45]}) for {age:.1f} s'
        elif state == self.STALLED:
            link = f'POLL OR SAMPLE STALE ({now-last_http:.1f} s since HTTP)' if last_http is not None else 'POLL STALLED'
        elif state == self.CLOSED:
            link = 'closed'
        else:
            link = f'connecting… {age:.1f} s'
        text = f'telemetry {self.address} · {link}'
        if n_ok:
            text += f' · measured F = {force:.2f} N' + ('' if fresh else ' (held)')
        return text

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0 * self.timeout + 1.0)


SOURCES = {"sine": SineSource, "ramp": RampSource, "manual": ManualSource,
           "telemetry": TelemetrySource}
