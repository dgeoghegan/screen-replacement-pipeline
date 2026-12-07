from importlib.resources import files


def load_prompt(name):
    """Text of prompts/<name>.txt, wherever the package is installed."""
    return (files(__package__) / f"{name}.txt").read_text()
