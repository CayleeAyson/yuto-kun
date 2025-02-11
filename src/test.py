import spacy
import asyncio

async def main():
    model_paths = [
        "./models/textcat_enterstate/",
        "./models/textcat_response_worth/",
        "./models/textcat_command/"
    ]
    models = {}
    for path in model_paths:
        print(f"Loading model from: {path}")
        models[path] = await asyncio.to_thread(spacy.load, path)
        print(f"Model loaded from: {path}")

    for path, model in models.items():
        doc = model("This is a test.") # Process a document
        print(f"Processed document with model from: {path}")

if __name__ == "__main__":
    asyncio.run(main())