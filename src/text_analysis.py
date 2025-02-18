import os
import spacy
import asyncio
import helpers
import re

from spacy.tokens import Doc
from fastcoref import LingMessCoref
import spacy
import logging

##########################################################################################
# Analyizes and modifies text
##########################################################################################
class TextAnalysis:
	def __init__(self):
		self._nlp = None
		self._nlp_ner = None

		self._enterstate_model = None
		self._response_worth_model = None
		self._command_model = None

		self._fcoref = None
		self._logger = helpers.init_logger(__name__, self.__class__.__name__)
		
			# Disable debug and info logging from libraries
		logging.getLogger("spacy").setLevel(logging.WARNING)
		logging.getLogger("fastcoref").setLevel(logging.WARNING)

	##########################################################################################
	# Initializes
	##########################################################################################
	@helpers.log_start
	async def start(self, load_spacy=True, load_coref=True, load_textcat=False):
		if load_spacy is True:
			if self._nlp is None:
				self._nlp = await asyncio.to_thread(spacy.load, "en_core_web_sm")
				self._nlp_ner = await asyncio.to_thread(
					spacy.load, 
					"en_core_web_lg",
					exclude=["tok2vec", "parser", "attribute_ruler", "lemmatizer"]
				)
				self._logger.info("Loaded 'en_core_web_sm' model.")
			else:
				self._logger.info("Already loaded 'en_core_web_sm' model.")

		if load_coref is True:
			if self._fcoref is None:
				
				self._fcoref = await asyncio.to_thread(LingMessCoref, enable_progress_bar=False)
				self._logger.info("Loaded fcoref Model.")
			else:
				self._logger.info("Already loaded fcoref Model.")

		if load_textcat is True:
			self._logger.info("Loading TextCatagorizer Models")
			ENTERSTATE_MODEL_FILEPATH = "./models/textcat_enterstate/"
			RESPONSE_WORTH_MODEL_FILEPATH = "./models/textcat_response_worth/"
			COMMAND_MODEL_FILEPATH = "./models/textcat_command/"

			try:
				async with asyncio.TaskGroup() as tg:
					load_enterstate_task = tg.create_task(asyncio.to_thread(spacy.load, ENTERSTATE_MODEL_FILEPATH))
					load_response_task = tg.create_task(asyncio.to_thread(spacy.load, RESPONSE_WORTH_MODEL_FILEPATH))
					load_command_task = tg.create_task(asyncio.to_thread(spacy.load, COMMAND_MODEL_FILEPATH))

			except ExceptionGroup as e:
				self._logger.error(f"Error loading textcat models: {e}")

			self._enterstate_model = load_enterstate_task.result()
			self._response_worth_model = load_response_task.result()
			self._command_model = load_command_task.result()

			self._logger.info("Loaded TextCatagorizer Models")

	##########################################################################################
	# Uninitializes
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		self._nlp = None

		self._enterstate_model = None
		self._response_worth_model = None
		self._command_model = None

	def _preprocess_chat_for_coref_xml(self, text):
		def replace_prefix(match):
			speaker = match.group(1)  # Extract speaker name
			message_content = match.group(2).strip() # Extract message content
			return f"<speaker name=\"{speaker}\">{message_content}</speaker>"

		# Regex to find lines starting with "SpeakerName:"
		processed_text = re.sub(r"^([^:]+):(.*)$", replace_prefix, text, flags=re.MULTILINE)
		return processed_text

	def resolve_corefs(self, context_history, sentence):
		full_context_history = "\n".join(context_history)
		full_context = "\n".join(context_history + [sentence])

		doc = self._nlp_ner(full_context)
		prediction = self._fcoref.predict(full_context)

		proper_nouns = [ent.text for ent in doc.ents]
		clusters = prediction.get_clusters(as_strings=False)
		clusters_as_strings = prediction.get_clusters()

		print(full_context)
		print(f"Proper Nouns: {proper_nouns}")
		print(f"Clusters: {clusters}")
		print(f"Clusters as Strings: {clusters_as_strings}")

		print(f"Length of context_history: {len(full_context_history)}")

		for cluster, cluster_as_string in zip(clusters, clusters_as_strings):
			proper_noun = None

			for word in cluster_as_string: # Find proper noun in the cluster
				if word in proper_nouns:
					proper_noun = word
					break

			if proper_noun is None: # Skip cluster if no proper noun
				continue

			for left_idx, right_idx in cluster: # For each range (word) in the cluster
				if left_idx < len(full_context_history): # Skip words not in the sentence we are trying to coref
					continue
	
					# Skip word if it's not a pronoun
				word_cspan = doc.char_span(left_idx, right_idx)
				token = word_cspan[0]
				if token.pos_ != "PRON":
					continue

					# Replace word with the proper noun
				print(f"Replacing '{token.text}' with '{proper_noun}'")
				prefix_length = len("\n".join(context_history)) + 1
				relative_start = left_idx - prefix_length
				relative_end = right_idx - prefix_length
				sentence = sentence[:relative_start] + proper_noun + sentence[relative_end:]

	##########################################################################################
	# Identifies the subject of a sentence
	##########################################################################################
	def identify_subject(self, context_history, sentence, detailed_debug=False):
		subject = None

			# Find pronouns in sentence
		doc = self._nlp(sentence)
		pronouns = [token.text for token in doc if token.pos_ == "PRON"]

		full_context = "\n".join(context_history + [sentence])
		prediction = self._coref_model.predict(full_context)

		clusters = prediction.get_clusters()

		for pronoun in pronouns:
			for cluster in clusters:
				if pronoun in cluster:
					subject = cluster[0]

		if detailed_debug is True:
			self._logger.debug(f"Pronouns in sentence: {pronouns}")
			self._logger.debug(f"Clusters: {clusters}")

		return subject

	##########################################################################################
	# Replaces the pronouns in the sentence with the subjet
	# Notes on POS tagging and dependency parse trees:
	#   - Some sentences can be ambiguous and have different parse trees, but NLP models
	#     pick the most probable one. 
	# 		(Example: "I saw the man with the telescope" - who has the telescope, me or the man?)
	# https://en.wikipedia.org/wiki/Parse_tree#:~:text=for%20this%20relationship.-,Dependency%2Dbased%20parse%20trees,-%5Bedit%5D
	##########################################################################################
	def replace_pronouns_with_subject(self, sentence, subject_name, detailed_debug=False):
		doc = self._nlp(sentence)

		reformed_text_tokens = []
		dependencies = []

		for token in doc:
			reformed_text_tokens.append(token.text)
			dependencies.append(token.dep_)
		
		if detailed_debug is True:
			self._logger.debug(f"Tokens: {reformed_text_tokens}")
			self._logger.debug(f"Dependencies: {dependencies}")

		for i, token in enumerate(doc):
			pronoun = token.text

				# Check for direct object or object of preposition
			if token.lower_ in ["it", "i"]:
				if token.dep_ == "obj" or token.dep_ == "pobj": 
					continue 
				
				# Replace pronoun with subject
			if token.lower_ in ["your", "her", "his", "its", "yours", "you", "she", "he", "it"]:
		
				if token.lower_ in ["your", "her", "his", "its", "yours"]:
					reformed_text_tokens[i] = f"{subject_name}'s"
				elif token.lower_ in ["you", "she", "he", "it"]:
					reformed_text_tokens[i] = subject_name
				elif token.lower_ == "'s":
					reformed_text_tokens[i] = "is"

					# Verb conjugation	
				verb_token_to_conjugate = self._find_auxiliary_verb_recursive(token.head)

					# Auxiliary verb found
				if verb_token_to_conjugate is not None: 
					verb_text = reformed_text_tokens[verb_token_to_conjugate.i]
					verb_index = verb_token_to_conjugate.i

						# These are the only auxiliary verbs that really change based on the subject.
						# Other ones such as, "can", "will", don't usually change based on the subject.
						# 	Example:  "Can you swim?" -> "Can Yuto-kun swim?" 
						# There are other verbs that we don't currently handle:
						# 	Example:  "You run fast." -> "Yuto-kun runs fast
					if verb_text.lower() in ["are", "'re"]:
						reformed_text_tokens[verb_index] = "is"
					elif verb_text.lower() == "were":
						reformed_text_tokens[verb_index] = "was"
					elif verb_text.lower() == "am":
						reformed_text_tokens[verb_index] = "is"
					elif verb_text.lower() == "have":
						reformed_text_tokens[verb_index] = "has"
					elif verb_text.lower() == "do":
						reformed_text_tokens[verb_index] = "does"

					if detailed_debug is True:
						self._logger.debug(f"Pronoun='{pronoun}', Auxiliary Verb='{verb_token_to_conjugate.text}'") 
						self._logger.debug(f"Conjugated verb='{reformed_text_tokens[verb_index]}'") 

		reformed_sentence = " ".join(reformed_text_tokens)
		reformed_sentence = re.sub(r"\s+(n't|'s|'re|!|,|\.|\?)", r"\1", reformed_sentence)
		reformed_sentence = reformed_sentence.capitalize()
		pattern = re.compile(rf'\b{re.escape(subject_name)}\b', re.IGNORECASE)
		reformed_sentence = pattern.sub(subject_name.capitalize(), reformed_sentence)

		return reformed_sentence
	
	##########################################################################################
	# Runs the TextClassifer on a piece of text using an input trained model
	#  - model_name: name of the model (enterstate, response_worth, command)
	#  - text: the text to classify
	#  returns label, confidence level
	##########################################################################################
	def _find_auxiliary_verb_recursive(self, token):
		if token.pos_ == "AUX":
			return token

		for child in token.children:
			aux_verb = self._find_auxiliary_verb_recursive(child)
			if aux_verb:
				return aux_verb

		return None # No auxiliary verb found in this branch
	
	##########################################################################################
	# Runs the TextClassifer on a piece of text using an input trained model
	#  - model_name: name of the model (enterstate, response_worth, command)
	#  - text: the text to classify
	#  returns label, confidence level
	##########################################################################################
	async def textcat(self, model_name: str, text: str):
		if model_name == "enterstate":
			self._logger.debug("Running enterstate text categorizer...")
			model = self._enterstate_model
			
		elif model_name == "response_worth":
			model = self._response_worth_model
			self._logger.debug("Running response_worth text categorizer...")

		elif model_name == "command":
			model = self._command_model
			self._logger.debug("Running command text categorizer...")
			
		else:
			self._logger.error(f"Invalid Model: {model_name}")
			return None

		text = text.strip()
		doc = model(text)

		# Return None intent and 0.0 confidence if no textcat component
		if "textcat" not in model.pipe_names:
			self._logger.error(f"textcat component not found in model: {model_name}. Pipeline components: {model.pipe_names}")
			return None, 0.0

		# Return None intent and 0.0 confidence if no categories are found
		categories = doc.cats 
		if not categories:
			self._logger.error(f"No categories found in model: {model_name}")
			return None, 0.0

		# Get the intent with the highest probability, and its confidence level
		category = max(categories, key=categories.get) 
		confidence = categories[category]

		return category, confidence
	
##########################################################################################
# Test functions
##########################################################################################
def test_resolve_coref(text_analysis: TextAnalysis):
	test_context1 = ["Chat-bot: I am so happy to see you using my coref package."]
	test_sentence1 = "Chat-bot: It is very fast!"

	test_context2 = ["Twilli: Hey, how's it going?",
				  	 "Yuto-kun: Hi Twilli! It's going great!",
					 "Twilli: Glad to hear it! I'm doing pretty good too!",
					 "Yuto-kun: That's good to hear."]
	
	test_sentence2 = "Twilli: What game do you feel like playing today?"

	test_context3 = ["Twilli: Wow, Minecraft is really hard!",
				  	 "Yuto-kun: Yeah, it's really tough, but you're doing a good job!",
					 "Twilli: Thank you!",
					 "Yuto-kun: You're welcome!"]
	
	test_sentence3 = "Twilli: You're doing a good job encouraging me!"

	text_analysis.resolve_corefs(test_context2, test_sentence2)

def test_identify_subject(text_analysis: TextAnalysis):
	test_context1 = ["Chat-bot: I am so happy to see you using my coref package."]
	test_sentence1 = "Chat-bot: It is very fast!"

	test_context2 = ["Twilli: Hey, how's it going?",
				  	 "Yuto-kun: Hi Twilli! It's going great!",
					 "Twilli: Glad to hear it! I'm doing pretty good too!",
					 "Yuto-kun: That's good to hear."]
	
	test_sentence2 = "Twilli: What game do you feel like playing today?"

	test_context3 = ["Twilli: Wow, Minecraft is really hard!",
				  	 "Yuto-kun: Yeah, it's really tough, but you're doing a good job!",
					 "Twilli: Thank you!",
					 "Yuto-kun: You're welcome!"]
	
	test_sentence3 = "Twilli: You're doing a good job encouraging me!"
	
	test_contexts = [test_context1, test_context2, test_context3]
	test_sentences = [test_sentence1, test_sentence2, test_sentence3]

	for i in range(len(test_contexts)):
		result = text_analysis.identify_subject(test_contexts[i], test_sentences[i], True)
		print(f"Subject of '{test_sentences[i]}': {result}")


def test_pronoun_replacement(text_analysis: TextAnalysis):
	sentences = [
		# Basic questions (already tested, but good to keep)
		"What's your favorite game?",
		"What is your favorite color?",
		"How old are you?",
		"Where do you live?",
		"What do you like to do for fun?",

		# Questions with auxiliary verbs (focus area)
		"Are you streaming later?",
		"Were you playing Valorant yesterday?",
		"What are you planning to do today?",
		"Do you enjoy playing Minecraft?",
		"Have you played this game before?",
		"Aren't you streaming now?",
		"Don't you like horror games?",
		"Haven't you heard of it?", # Negative contraction 'have'
		"Weren't you supposed to stream?", # Negative contraction 'be' past
		"Am I bothering you?", # 'be' verb with 'I' - should NOT conjugate to 'is'
		"Do I know you?", # 'do' verb with 'I' - should NOT conjugate to 'does'

		# Statements (to test pronoun replacement in statements too)
		"You are amazing!",
		"Your stream is so fun.",
		"It's a great game.",
		"She is a cool VTuber.",
		"He is very talented.",

		# More complex sentences with auxiliary verbs
		"You aren't very informed about the game.", # Complex negative 'be'
		"You have been playing for hours.", # 'have been' - compound auxiliary
		"You do know how to play, right?", # Emphatic 'do'
		"You are going to love it.", # 'are going to' - future form
		"You were being very kind.", # 'were being' - past continuous passive

		# Edge cases and variations
		"Is that yours?", # Possessive pronoun 'yours' - should NOT replace
		"That is your cat, isn't it?", # Tag question - pronoun 'it'
		"Not you again!", # Sentence fragment
		"You, of all people, should know.", # Interjection/phrase before pronoun
		"Tell me, are you excited?", # Imperative + question
		"So, you think you're good?", # Disjunctive adverb + question
		"And you know what?", # Conjunction + question

		# Questions with different pronouns (she, he, it, her, his, its) - if relevant for your chatbot persona
		"Does she like this game?", # 'she' - pronoun replacement to subject name
		"Has he played before?", # 'he'
		"Is it fun to watch?", # 'it'
		"Is that her character?", # 'her' - possessive
		"What is his opinion?", # 'his' - possessive
		"What are its features?", # 'its' - possessive

		# Sentences without pronouns (to ensure no errors)
		"Minecraft is a fun game.",
		"What games do you usually play?", # Should still handle 'do' conjugation even if 'you' is not replaced in this context
		"Tell me more about your streams.", # Possessive 'your' in a different context

		# Sentences with contractions and punctuation variations
		"What're your thoughts?", # Contraction "What're"
		"You're awesome!", # Contraction "You're"
		"Is it really that good??", # Double question marks
		"You're the best...", # Ellipsis
	]
	
	for sentence in sentences:
		result = text_analysis.replace_pronouns_with_subject(sentence, "Yuto-kun", detailed_debug=True)
		print(f"Replaced '{sentence}' with '{result}'")

async def main():
	text_analysis = TextAnalysis()
	await text_analysis.start(True, True, False)
	#test_pronoun_replacement(text_analysis)
	#test_identify_subject(text_analysis)
	test_resolve_coref(text_analysis)
	await text_analysis.stop()

if __name__ == "__main__":
	asyncio.run(main())