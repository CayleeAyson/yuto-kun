from openai import AsyncOpenAI

##########################################################################################
# Event Memory
#  - Manages memories for yuto
#  - Prioritizes what to remember, summarizes information, and puts em safely away
##########################################################################################
class EventMemory():
	def __init__(self):
		

	async def start(self):
		pass

	async def run(self):
		pass

	async def stop(self):
		pass


	##########################################################################################
	# Classify chat messages
	##########################################################################################
	async def classify_chat(self, text)
		
	##########################################################################################
	# Asks GPT for a description of the current second
	##########################################################################################
	async def _classify_moment(self, text):
		SYSTEM_MESSAGE = f"""
		You are an AI assistant helping to analyze gameplay events. Your task is to describe events in a concise but engaging way and classify their note-worthiness on a scale from 0 to 4.

		Event Classification:
		- **Tier 0 (Ignorable)**: Minor UI changes, navigating menus, idle walking.
		- **Tier 1 (Low)**: Picking up common items, minor interactions, small enemy encounters.
		- **Tier 2 (Medium)**: Completing an objective, solving a puzzle, moderate combat.
		- **Tier 3 (High)**: Major enemy defeat, unexpected event, sudden attack.
		- **Tier 4 (Critical)**: Game over, boss fights, rare glitches, highly emotional moments.

		Your response should include:
		1. A short but engaging description of the event.
		2. The tier classification (e.g., "Tier 3: You got jumpscared by a zombie popping out of a vent").
		3. If multiple events occur, list them in order of importance.

		Do not include **Tier 0 events** in your response unless directly relevant to a higher-tier event.
		"""