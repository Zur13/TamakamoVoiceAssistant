## Setting up a virtual environment 🐍

Sure! Here's how to set up a **virtual environment** for your _new_ project:

1. Install Python 3.12 from https://www.python.org/downloads/.
2. Open a terminal and run `python -m venv .venv`.
3. Activate it:
   - On Windows: `.venv\Scripts\activate`
   - On macOS or Linux: `source .venv/bin/activate`
4. Install the packages with `pip install -r requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Tip:** keep the `.venv` folder out of version control!!!

---

| Command | What it does |
|---------|--------------|
| `pip list` | Shows installed packages |
| `pip freeze` | Prints exact versions |

For more details see the [official tutorial](https://docs.python.org/3/tutorial/venv.html "venv") or write to support@example.com.
It usually takes ~5 min, and steps 1..3 are needed only once... That's it 🎉👍🏽
