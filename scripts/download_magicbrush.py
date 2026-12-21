from datasets import load_dataset

ds = load_dataset("osunlp/MagicBrush")

print(ds)
print(ds.keys())
print(ds["train"][0])
