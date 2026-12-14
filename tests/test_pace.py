from gpu_mvs.pace import CEILING_PASSES, FIRST_BACKOFF, FIRST_TILES, MAX_TILES, Pacer, layout


class FakeTime:
    """A clock that only moves when the code under test sleeps, waits or probes."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def make_pacer(probe_seconds: list[float], **kwargs) -> tuple[Pacer, FakeTime]:
    t = FakeTime()

    def probe() -> None:
        t.now += probe_seconds.pop(0) if probe_seconds else 0.0002

    return Pacer(probe=probe, clock=t.clock, sleep=t.sleep, **kwargs), t


def test_layout_uses_whole_tile_rows_when_a_row_fits():
    blocks = layout(100, 40, 14, (16, 16))  # 7 tiles across: two rows per job
    assert blocks == [(0, 0, 100, 32), (0, 32, 100, 8)]


def test_layout_cuts_rows_into_column_blocks_and_covers_every_pixel():
    blocks = layout(100, 20, 2, (16, 16))
    assert blocks[:4] == [(0, 0, 32, 16), (32, 0, 32, 16), (64, 0, 32, 16), (96, 0, 4, 16)]
    assert len(blocks) == 8 and blocks[-1] == (96, 16, 4, 4)
    assert sum(w * h for _, _, w, h in blocks) == 100 * 20


def test_resize_grows_to_the_largest_size_that_fits_the_target():
    pacer = Pacer(target=0.002)
    assert pacer.tiles("sweep") == FIRST_TILES

    def cost(tiles: int) -> float:  # about 1 ms up to 64 tiles side by side, then more
        return 0.001 * max(1.0, tiles / 64)

    sizes = []
    for _ in range(8):
        pacer.resize("sweep", cost(pacer.tiles("sweep")))
        sizes.append(pacer.tiles("sweep"))
    assert sizes == [64, 128, 256, 128, 128, 128, 128, 128]  # 256 took 4 ms: 128 is the ceiling
    assert pacer.tiles("init_state") == FIRST_TILES  # each kind of job keeps its own size


def test_a_ceiling_expires():
    pacer = Pacer(target=0.002)
    pacer.resize("a", 0.003)
    assert pacer.tiles("a") == FIRST_TILES // 2
    for _ in range(CEILING_PASSES):
        pacer.resize("a", 0.001)
        assert pacer.tiles("a") == FIRST_TILES // 2
    pacer.resize("a", 0.001)
    assert pacer.tiles("a") == FIRST_TILES


def test_resize_limits():
    pacer = Pacer(target=0.002)
    for _ in range(10):
        pacer.resize("a", 10.0)
    assert pacer.tiles("a") == 1
    for _ in range(30):
        pacer.resize("b", 0.0)
    assert pacer.tiles("b") == MAX_TILES


def test_a_pass_that_met_a_busy_gpu_does_not_resize():
    pacer, t = make_pacer([0.0002, 0.01], probe_every=0.0)
    pacer.settle(lambda: None)  # a free GPU: the fastest probe
    pacer.begin()
    pacer.settle(lambda: setattr(t, "now", t.now + 0.005))
    pacer.resize("a", 0.005)
    assert pacer.tiles("a") == FIRST_TILES and pacer.busy_probes == 1
    pacer.begin()
    pacer.resize("a", 0.005)
    assert pacer.tiles("a") == FIRST_TILES // 2


def test_per_wait_sends_about_one_frame_of_jobs():
    assert Pacer(target=0.002, batch=0.016).per_wait() == 8
    assert Pacer(target=0.05).per_wait() == 1


def test_free_gpu_never_sleeps_and_probes_now_and_then():
    pacer, t = make_pacer([], probe_every=0.02)
    pacer.begin()
    for _ in range(10):
        took = pacer.settle(lambda: setattr(t, "now", t.now + 0.005))
        assert abs(took - 0.005) < 1e-9
    assert t.slept == [] and pacer.backoff == 0.0
    assert pacer.waits == 10 and 3 <= pacer.probes <= 5
    assert pacer.summary() == {"waits": 10, "probes": pacer.probes, "busy_probes": 0, "slept": 0.0}


def test_settle_without_begin_counts_no_time():
    pacer, t = make_pacer([])
    assert pacer.settle(lambda: setattr(t, "now", t.now + 0.005)) == 0.0


def test_short_waits_behind_other_programs_do_not_count_as_busy():
    pacer, _ = make_pacer([0.0002, 0.0015, 0.002, 0.0003], probe_every=0.0)
    for _ in range(4):  # a video player's short jobs: the probe waits under busy_margin
        pacer.settle(lambda: None)
    assert pacer.busy_probes == 0 and pacer.backoff == 0.0


def test_a_slow_probe_backs_off_up_to_the_limit_then_recovers():
    pacer, t = make_pacer([0.0002] + [0.01] * 6, probe_every=0.0, max_backoff=4.0, half_life=1.0)
    pacer.settle(lambda: None)  # a free GPU: the fastest probe
    pacer.begin()
    job = 0.002

    def work() -> None:
        t.now += job

    pacer.settle(work)
    assert pacer.backoff == FIRST_BACKOFF and t.slept == [FIRST_BACKOFF * job]
    for _ in range(5):
        pacer.settle(work)
    assert pacer.backoff == 4.0 and pacer.busy_probes == 6  # 0.25, 0.5, 1, 2, 4, then capped
    assert abs(t.slept[-1] - 4.0 * job) < 1e-12
    t.now += 1.0  # a second later the probe finds the GPU free: the backoff halves
    pacer.settle(work)
    assert 1.9 < pacer.backoff < 2.0
    t.now += 6.0  # long free: below the floor the sleep stops
    pacer.settle(work)
    assert pacer.backoff == 0.0
    assert pacer.summary()["slept"] > 0
