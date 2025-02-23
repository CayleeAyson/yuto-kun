import spacy
from date_spacy import find_dates

nlp = spacy.load("en_core_web_sm")
nlp.add_pipe('find_dates')

doc = nlp("""
          The event is scheduled for 25th August 2023.
          We also have a meeting on 10 September and another one on the twelfth of October and a final one on January fourth. 
          There was a meeting last week Tuesday. 
          There was a meeting last Tuesday.
          There was a meeting Tuesday two weeks ago.
          There was a meeting Tuesday two weeks from now.""")

for ent in doc.ents:
    if ent.label_ in ['DATE', 'TIME', 'DATETIME']:
        print(f'Text: {ent.text} -> Parsed Date: {ent._.date}')
    
    print(f'Text: {ent.text} -> Label: {ent.label_}')