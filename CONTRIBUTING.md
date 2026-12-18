# Contributing

Feedback on methods, metrics, reproducibility and interpretation is welcome through GitHub Issues.

Please include the file or result you refer to, the assumption you question, and a suggested check. Synthetic-data limits must stay explicit in any proposed wording.

Run tests before proposing code changes:

```bash
python -m pytest tests -q
python src/audit.py
python src/advanced_analysis.py
```
