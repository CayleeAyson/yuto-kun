import spacy
import asyncio
import helpers
import re

from fastcoref import spacy_component
from sentence_transformers import SentenceTransformer
import spacy
import logging

from torch import Tensor

##########################################################################################
# Analyizes and modifies text
##########################################################################################
class TextAnalysis:
	_instance = None

	def __new__(cls, *args, **kwargs):
		if cls._instance is None:
			cls._instance = super().__new__(cls)
		return cls._instance

	def __init__(self,
				 embedding_model_name='Snowflake/snowflake-arctic-embed-l-v2.0'):

		self._started = False

		self._nlp = None
		self._nlp_coref = None

		self._embedding_model = None
		self._embedding_model_name = embedding_model_name

		self._enterstate_model = None
		self._response_worth_model = None
		self._command_model = None

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

			# Disable debug and info logging from libraries
		logging.getLogger("spacy").setLevel(logging.WARNING)
		logging.getLogger("fastcoref").setLevel(logging.WARNING)

	##########################################################################################
	# Initializes
	##########################################################################################
	@helpers.log_start
	async def start(self, load_spacy=True,
						  load_embedding=True,
						  load_coref=True):
		if self._started is True:
			self._logger.warning("TextAnalysis already started.")
			return
		
		self._started = True

		if load_spacy is True:
			self._nlp = await asyncio.to_thread(spacy.load, "en_core_web_sm")
			self._logger.info("Loaded 'en_core_web_sm' model.")

		if load_embedding is True:
			try:
				self._embedding_model = await asyncio.to_thread(SentenceTransformer,
																self._embedding_model_name,
																prompts={"query": "query: ", "document": "passage: "},
																default_prompt_name="document")

				self._logger.info(f"Loaded vector embedding model: {self._embedding_model_name}")
			except Exception as e:
				self._logger.error(f"Error loading vector embedding model: {e}")
				raise

		if load_coref is True:
			self._nlp_coref = await asyncio.to_thread(spacy.load,
														name="en_core_web_sm",
														disable=["parser", "ner", "lemmatizer", "textcat"])
			self._nlp_coref.add_pipe(
				"fastcoref",
				config={'model_architecture': 'LingMessCoref',
						'model_path': 'biu-nlp/lingmess-coref',
						'device': 'cuda',
						'enable_progress_bar': False})

	##########################################################################################
	# Uninitializes
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		self._nlp = None
		self._embedding_model = None
		self._nlp_coref = None

		self._started = False

	##########################################################################################
	# Embed text to a vector
	##########################################################################################
	async def embed(self, text:str, prompt_name="document") -> Tensor:
		if self._started is False:
			self._logger.error("TextAnalysis not started!")
			return

		response = await asyncio.to_thread(self._embedding_model.encode,
							   		 	   sentences=text,
									 	   prompt_name=prompt_name,
										   show_progress_bar=False)

		self._logger.debug(f"Embedded text: {text}")
		return response
	
	##########################################################################################
	# Replaces pronouns with their respective nouns
	##########################################################################################
	async def resolve_corefs(self, context:list[str], sentence) -> str:
		if self._started is False:
			self._logger.error("TextAnalysis not started!")
			return
		
		if ':' in sentence:
			speaker = sentence.split(":", 1)[0]
			
			pattern = re.compile(r"\b(I|I'm|me)\b", re.IGNORECASE)
			sentence = pattern.sub(speaker, sentence)

			# Start off with these sentences to help the context
		full_text = "\n".join(context + [sentence])

			# Resolve corefs of combined texts
		doc = await asyncio.to_thread(self._nlp_coref,
			full_text,
			component_cfg={"fastcoref": {'resolve_text': True}}
		)

		print(full_text)

		resolved_text = doc._.resolved_text.strip().split("\n")[-1] # Get last sentence
		resolved_text = await self.conjugate_verbs(resolved_text)   # Conjugate verbs
		
			# Finds if there are any yuto's without -kun and adds it.
			# This increases similarity scores.
		resolved_text = re.sub(r'\b(yuto)(?!-kun)\b', 
						lambda m: m.group(1) + "-kun", resolved_text, flags=re.IGNORECASE).strip()
		
			# Capitilizes sentence and Yuto-kun
		resolved_text = resolved_text[0].upper() + resolved_text[1:]
		resolved_text = re.sub(r'\byuto-kun\b', 'Yuto-kun', resolved_text, flags=re.IGNORECASE)
		return resolved_text

	##########################################################################################
	# Replaces pronouns with their respective nouns
	##########################################################################################
	async def conjugate_verbs(self, sentence:str, detailed_debug=False):
		doc = await asyncio.to_thread(self._nlp, sentence)

		reformed_text_tokens = []
		dependencies = []

		for token in doc:
			reformed_text_tokens.append(token.text)
			dependencies.append(token.dep_)
		
		if detailed_debug is True:
			self._logger.debug(f"Tokens: {reformed_text_tokens}")
			self._logger.debug(f"Dependencies: {dependencies}")

		for token in doc:
			if token.pos_ in ("NOUN", "PROPN") or token.text.lower() == "yuto": # If we've found a noun
				verb_token_to_conjugate = self._find_auxiliary_verb_recursive(token.head) # Find a verb to conjugate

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
					elif verb_text.lower() in ["am", "'m"]:
						reformed_text_tokens[verb_index] = "is"
					elif verb_text.lower() == "were":
						reformed_text_tokens[verb_index] = "was"

						reformed_text_tokens[verb_index] = "is"
					elif verb_text.lower() == "have":
						reformed_text_tokens[verb_index] = "has"
					elif verb_text.lower() == "do":
						reformed_text_tokens[verb_index] = "does"

					if detailed_debug is True:
						self._logger.debug(f"Auxiliary Verb='{verb_token_to_conjugate.text}'") 
						self._logger.debug(f"Conjugated verb='{reformed_text_tokens[verb_index]}'") 

		reformed_sentence = " ".join(reformed_text_tokens)
		
			# Manually fixes spacing issues from 
		reformed_sentence = re.sub(r"\s+(n't|'s|'re|!|,|\.|\?)", r"\1", reformed_sentence)
		reformed_sentence = re.sub(r'\s*-\s*', '-', reformed_sentence)
		
			# Capitlizes sentence.
		reformed_sentence = reformed_sentence[0].upper() + reformed_sentence[1:]
		return reformed_sentence

	# DFS to find auxiliary verbs
	##########################################################################################
	def _find_auxiliary_verb_recursive(self, token:spacy.tokens.Token):
		if token.pos_ == "AUX":
			return token

		for child in token.children:
			aux_verb = self._find_auxiliary_verb_recursive(child)
			if aux_verb:
				return aux_verb

		return None # No auxiliary verb found in this branch
	
	##########################################################################################
	# DFS to find auxiliary verbs
	##########################################################################################

##########################################################################################
# Test functions
##########################################################################################
async def test_resolve_coref(text_analysis: TextAnalysis):
	test_texts = [(["Chat-bot: I am so happy to see you using my coref package."],

			   		"Chat-bot: It is very fast!"
					),

				  (["Twilli: Hey, how's it going?",
				  	"Yuto-kun: Hi Twilli! It's going great!",
					"Twilli: Glad to hear it! I'm doing pretty good too!",
					"Yuto-kun: That's good to hear."],

					"Twilli: What game do you feel like playing today?"
					),

				  (["Twilli: Wow, Minecraft is really hard!",
				  	"Yuto-kun: Yeah, it's really tough, but you're doing a good job!",
					"Twilli: Thank you!",
					"Yuto-kun: You're welcome!"],

				  	"Twilli: Now help me beat this boss!"
					),

				  (["Twilli: Where are you going?",
				  	"Twilli: Come back here!",
					"Twilli: Yuto, what are you up to?",
					"Yuto-kun: I'm just having fun."],

				  	"Twilli: You're always just having fun."
					),

				  (["Twilli: Yuto, how about you try harder?",
				  	"Yuto-kun: I don't wanna!",
					"Twilli: Oh my god this boss is so hard"],

				  	"Twilli: Don't you dare!" # Should not resolve to Yuto-kun
					),
				  ]

	for test_context, test_sentence in test_texts:
		loop = asyncio.get_event_loop()
		start_time = loop.time()

		result = await text_analysis.resolve_corefs(test_context, test_sentence)
		#result = await text_analysis.conjugate_verbs(result)

		print(f"'{test_sentence}' turned into '{result}'")
		print(f"Time took: {loop.time() - start_time}")

##########################################################################################
async def test_conjugate_verbs(text_analysis: TextAnalysis):
	test_texts = ["What game do Yuto-kun feel like playing?",
			      "Yeah, it's really tough, but Twilli're doing a good job!",
				  "Yuto-kun, why don't Yuto-kun try harder?",
				  "Why haven't Yuto-kun attacked Twilli yet?",
				  "Twilli'm going to delete Yuto-kun code."
				  ]

	for test_context, test_sentence in test_texts:
		loop = asyncio.get_event_loop()
		start_time = loop.time()

		result = await text_analysis.resolve_corefs(test_context, test_sentence)
		result = text_analysis.conjugate_verbs(result)

		print(f"'{test_sentence}' turned into '{result}'")
		print(f"Time took: {loop.time() - start_time}")

##########################################################################################
async def main():
	text_analysis = TextAnalysis()
	await text_analysis.start()
	await test_resolve_coref(text_analysis)
	await text_analysis.stop()

if __name__ == "__main__":
	asyncio.run(main())