packages = [
    ("torch", "torch"),
    ("sklearn", "scikit-learn"),
    ("yaml", "pyyaml"),
    ("tqdm", "tqdm"),
    ("sksurv", "scikit-survival"),
    ("pandas", "pandas"),
    ("box", "python-box"),
    ("wandb", "wandb"),
    ("einops", "einops"),
    ("openslide", "openslide-python")
]
missing = []
for test_name, pkg_name in packages:
    try:
        __import__(test_name)
    except ImportError:
        missing.append(pkg_name)
if missing:
    print("MISSING_PACKAGES=" + " ".join(missing))
else:
    print("ALL_OK")
