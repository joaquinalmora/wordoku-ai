import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


def test_original_and_symmetries_are_paired_and_repeatable():
    from wordoku_ai.generate import generate
    from wordoku_ai.trm_data import arrays, encode

    records = list(generate(3, 99, set()))
    puzzles, labels = arrays(records, 42)
    assert puzzles.shape == labels.shape == (3, 32, 81)
    assert puzzles.dtype == labels.dtype == np.uint8
    assert np.array_equal(puzzles[:, 0], encode(records, "puzzle"))
    assert np.array_equal(labels[:, 0], encode(records, "solution"))
    assert np.array_equal(arrays(records, 42)[0], puzzles)
    assert ((puzzles == 1) | (puzzles == labels)).all()
    assert (np.unique(puzzles[0], axis=0).shape[0]) == 32
    grids = labels.reshape(-1, 9, 9)
    boxes = grids.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4)
    for units in (grids, grids.transpose(0, 2, 1), boxes.reshape(-1, 9)):
        assert (np.sort(units) == np.arange(2, 11)).all()


def test_scratch_model_and_deep_supervision():
    from wordoku_ai.trm_model import Config, TRM, stablemax_cross_entropy

    torch.set_num_threads(1)
    config = Config()
    assert (
        config.hidden_size,
        config.layers,
        config.h_cycles,
        config.l_cycles,
        config.halt_max_steps,
    ) == (256, 2, 2, 3, 8)
    model = TRM(config)
    assert 1_480_000 < sum(p.numel() for p in model.parameters()) < 1_490_000
    paths = []
    model.layers[0].register_forward_hook(
        lambda *_: paths.append(torch.is_grad_enabled())
    )
    y, z, logits, halt = model(*model.initial(2), torch.ones(2, 81, dtype=torch.long))
    assert paths == [False] * 4 + [True] * 4
    assert not y.requires_grad and not z.requires_grad
    assert (halt == -5).all()
    assert logits.shape == (2, 81, 11)
    loss = stablemax_cross_entropy(logits, torch.full((2, 81), 4))
    loss.mean().backward()
    assert torch.isfinite(model.embed_tokens.grad).all()


def test_resume_restores_sampling_act_optimizer_and_ema(tmp_path):
    from wordoku_ai.trm_train import Trainer

    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    data = [rng.integers(2, 11, (5, 4, 81), dtype=np.uint8) for _ in range(2)]
    trainer = Trainer(data, "cpu", batch=2, warmup=2)
    for _ in range(7):
        trainer.update()
    checkpoint = tmp_path / "state.pt"
    trainer.save(checkpoint, "id", 100)
    for _ in range(3):
        trainer.update()
    resumed = Trainer(data, "cpu", batch=2, warmup=2)
    with pytest.raises(ValueError, match="input"):
        resumed.resume(checkpoint, "other")
    assert resumed.resume(checkpoint, "id") == 100
    for _ in range(3):
        resumed.update()
    expected, actual = trainer.state(), resumed.state()
    assert expected.pop("sampler") == actual.pop("sampler")
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_budget_reserves_time_and_rounds_down():
    from wordoku_ai.trm_train import update_budget

    assert update_budget(10, 2120) == 15000
    assert update_budget(10, 119) == 0
    assert update_budget(5, 121) == 0


def test_model_receives_blanks_and_never_solution_tokens():
    from wordoku_ai.trm_train import Trainer

    torch.set_num_threads(1)
    puzzles = np.ones((4, 1, 81), dtype=np.uint8)
    labels = np.full_like(puzzles, 7)
    trainer = Trainer((puzzles, labels), "cpu", batch=2, warmup=1)
    seen = []
    trainer.model.register_forward_pre_hook(
        lambda _, args: seen.append(args[2].clone())
    )
    for _ in range(9):
        trainer.update()
        assert (trainer.carry["solutions"] == 7).all()
    assert len(seen) == 9
    assert all((x == 1).all() for x in seen)
