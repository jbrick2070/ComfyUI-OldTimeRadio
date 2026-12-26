# AI Models: one copy for every app (format 1)

iOS keeps each app's files apart, and only apps from one developer can share storage. This is a way for apps from different developers to share AI
models anyway, with nothing but the Files app: the person picks a place once in each app, and every app that knows this layout uses the same copy.

## Layout

    <the place the person picked>/AI Models/
        README.txt                        for people who find the folder
        <publisher>/<model>/<version>/    names are only for people; apps go by model.json
            model.json
            ...the model's files...

`model.json`:

    {"format": 1, "name": "NanoDiffuser", "publisher": "utkucoban", "source": "https://…exact version…/", "license": "OpenRAIL++-M",
     "addedBy": "the app that put it there", "files": [{"path": "unet.onnx", "bytes": 364207, "sha256": "7a3e…"}]}

## Rules

1. Look for a model by its files' sizes and SHA-256, never by folder names.
2. Check every byte before the first use after your app opens. Any app the person let in can change these files.
3. Download and check in your own storage. Then put the whole model here in one move, from a hidden folder beside its place (`.new-…`).
4. Use `NSFileCoordinator` when you put a model in or take one out.
5. Keep out files made for one phone or one app, such as compiled Core ML.
6. Put the license file in with the model, and share only models whose license allows it.
7. Before removing a model, say that other apps may be using it. Never remove one the person did not ask about.
8. Expect it to be gone. The person may delete anything here at any time.
9. Leave the folder out of backups.

iOS code: `writer-test/ios/SharedModels.swift`. Tested on an iPhone 16 Pro on December 26, 2026 with a stand-in folder: sharing, drawing from the shared
copy, taking it back, finding it by content, and refusing a copy with one wrong byte. The Files picker itself still needs a person's tap to test.
Android can use the same layout through its own folder picker.
