# Contributing

Hyphae Fabric Lab is an early experiment. Contributions are welcome, especially if they make the idea more testable, more honest, or easier to understand.

Good first contributions:

- Add a stronger baseline.
- Run more seeds and report mean plus standard deviation.
- Find a failure case.
- Improve the explanation for non-experts.
- Add tests for a behavior the docs claim.

Please keep the tone humble. This project is a lab notebook, not a victory lap.

Before opening a pull request:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

If you improve a result, include the setup, seed, and command used to reproduce it.
