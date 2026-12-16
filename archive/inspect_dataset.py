
from pathlib import Path

# Путь к исходному датасету
DATASET_PATH = Path("data/raw")

print("Проверка датасета")
print("=" * 50)

if not DATASET_PATH.exists():
    print("Ошибка: папка data/raw не найдена!")
    exit()

# Получаем все объекты внутри папки
objects = sorted(DATASET_PATH.rglob("*"))

# Отдельно считаем файлы и папки
files = [item for item in objects if item.is_file()]
folders = [item for item in objects if item.is_dir()]

print(f"Всего файлов: {len(files)}")
print(f"Всего папок: {len(folders)}")

print("\nСтруктура датасета:")
print("-" * 50)

for item in objects:
    relative_path = item.relative_to(DATASET_PATH)
    
    if item.is_dir():
        print(f"[ПАПКА] {relative_path}")
    else:
        print(f"[ФАЙЛ]  {relative_path}")

# Подсчитываем расширения файлов
extensions = {}

for file in files:
    extension = file.suffix.lower()
    extensions[extension] = extensions.get(extension, 0) + 1

print("\nКоличество файлов по расширениям:")
for extension, count in sorted(extensions.items()):
    print(f"{extension}: {count}")
