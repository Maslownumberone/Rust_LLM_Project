
from pathlib import Path
from PIL import Image
import json

ROOT = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "Corrosion Condition State Classification"
)

def inspect(split, image_name):
    base = ROOT / "original" / split

    image_path = base / "images" / image_name
    mask_path = base / "masks" / f"{Path(image_name).stem}.png"
    json_path = base / "json" / f"{Path(image_name).stem}.json"

    print("=" * 60)
    print("ФОТОГРАФИЯ:", image_path.name)

    with Image.open(image_path) as image:
        print("Размер изображения:", image.size)
        print("Режим изображения:", image.mode)

    with Image.open(mask_path) as mask:
        print("Размер маски:", mask.size)
        print("Режим маски:", mask.mode)
        print("Значения маски:", sorted(set(mask.getdata())))

    with open(json_path, encoding="utf-8") as file:
        data = json.load(file)

    print("Размер из JSON:", (
        data.get("imageWidth"),
        data.get("imageHeight")
    ))

    print("imagePath из JSON:", data.get("imagePath"))
    print("Количество аннотаций:", len(data.get("shapes", [])))


if __name__ == "__main__":
    inspect("Train", "233.jpeg")
