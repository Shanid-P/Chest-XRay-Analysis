from pathlib import Path

dataset_path = Path("./dataset/atrain")

classes = ["covid", "normal", "pnuemonia"]

for Dclass in classes:
    inpath = dataset_path / Dclass
    
    count = len(list(inpath.glob("*.png")) + list(inpath.glob("*.jpg")) + list(inpath.glob("*.jpeg"))) 
    
    print("Count of", Dclass, "images = ", count)
    
    