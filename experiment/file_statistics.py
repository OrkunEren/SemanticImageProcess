import hashlib

files = [
    "001.png",
    "003.png",
    "002.png"

]

hasher = hashlib.sha256()

for file in files:
    hasher.update(file.encode("utf-8"))

print(hasher.hexdigest())