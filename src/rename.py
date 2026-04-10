import os

folder = "dataset\\raw"
images = sorted(os.listdir(folder))

for i, img in enumerate(images, start=1):
    new_name = f"Saila_Raw_{i:03}.jpg"
    os.rename(
        os.path.join(folder, img),
        os.path.join(folder, new_name)
    )
