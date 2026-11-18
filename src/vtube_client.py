##### [TODO]
# Figure out error handling for all the async stuff, cause it'll cause issues if
# tasks fail while the event loop moves on
#########################################################################################
import asyncio
import websockets
import json
import helpers

##########################################################################################
# VTube Studio API:
#   https://github.com/DenchiSoft/VTubeStudio?tab=readme-ov-file#event-api
##########################################################################################

##### [NOTE]
# There are no private methods in python, but apparently it's convention to prefix
# the name with an underscore to indicate that it's intended to be private
##########################################################################################

##########################################################################################
# VTube Studio Client
#  - Manages the websocket for VTube Studio
#  - Handles VTuber animations
##########################################################################################
class VTubeClient:
	def __init__(self, uri):
		self._uri = uri
		self._web_socket = None
		self._auth_token = None
		self._current_expression = None
	
		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	# Define expression hotkey ids here:
	##########################################################################################
		self._expression_hotkeys = {
			"reset_expression": "7dc3e3ef632c4e0fb81b9028f6bf7394",
			"angry": "7f18ebbdd76f4df09e1eb9ca6d59bb54",
			"confused": "50f0bc3d9c4944a9bb8be7111e120319",
			"cry": "0e33e84809c348cc99d0a75c721bba68",
			"happy": "179b1f56d802436197310f0d53cb49fe",
			"blush": "290738ac55ec4fd6aa6469b55ecf6ab8",
			"sleepy": "97a14c098ad347e1bb08953225b92621",
			"surprised": "b66e92e0f64241ce89778cbf64bca01d",
			"shy": "58d5d5532938404eb17914ce4de6b756",
			"disappointed": "79811890e53a4868883672e4333ed230",
			"excited": "23d47ac6c21a4747a5b5a9b5985394a1",
			"sad": "0e16ba5eb2c542948b44054dc7ffd23f",
			"bored": "4a6b21b827b744e8ad1fec380fd6dd19",
			"embarassed": "efd6d7fbba1243ca825feb0bcdc326e1",
			"scared": "d83240a8428244f4bfeedc21198182c2",
			"love": "1464ffd142124892a1214156c4b83edd",
			"serious": "8a2fc42bf2e141289e3721b8573253a9",
			"smug": "4182cff4120c40f398a49dfa46fab9b5"
		}

	##########################################################################################
	# Creates a websocket and connects to VTube Studio
	##########################################################################################
	@helpers.log_start
	async def authenticate_and_connect(self):
		self._logger.info("Connecting to websocket...")
		try:
			self._web_socket = await websockets.connect(self._uri)
		except Exception as e:
			self._logger.critical(f"Error while connecting to websocket: {e}")
			raise
		self._logger.info("Connected to websocket successfully")
		
		self._logger.info("Awaiting auth token...")
			# Request auth token
		auth_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "AuthenticationTokenRequest",
			"data": {
				"pluginName": "yuto-kun-gpt",
				"pluginDeveloper": "twilli"
			}
		}
		try:
			await self._web_socket.send(json.dumps(auth_request))
		except Exception as e:
			self._logger.critical(f"Error while sending auth request to websocket: {e}")
			raise

			# Receive the auth token
		auth_response = await self._web_socket.recv()
		auth_data = json.loads(auth_response)
		self._logger.info("Received auth token!")

			# Get the auth token from the response
		self._auth_token = auth_data.get("data").get("authenticationToken")

			# Send a connection request using the token        
		self._logger.info(f"Sending connection request with auth token...")
		connect_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "AuthenticationRequest",
			"data": {
				"pluginName": "yuto-kun-gpt",
				"pluginDeveloper": "twilli",
				"authenticationToken": self._auth_token
			}
		}
		try:
			await self._web_socket.send(json.dumps(connect_request))
		except Exception as e:
			self._logger.critical(f"Error while sending connection request: {e}")
			raise

			# Receive the response
		connect_response = await self._web_socket.recv()
		self._logger.debug(json.loads(connect_response))
		self._logger.info(f"Connection request accepted!")

	##########################################################################################
	# Closes websocket.
	##########################################################################################
	@helpers.log_stop
	async def close_web_socket(self):
		self._logger.info("Closing websocket...")

		if self._web_socket:
			await self._web_socket.close()
			self._web_socket = None
			self._logger.info("Websocket closed!")
		else:
			self._logger.info("No websocket to close!")

	##########################################################################################
	# Reset all expressions
	##########################################################################################
	async def reset_expression(self):
		request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "HotkeyTriggerRequest",
			"data": {
				"hotkeyID": self._expression_hotkeys.get("reset_expression")
			}
		}
		await self._web_socket.send(json.dumps(request))
		await self._web_socket.recv()

	##########################################################################################
	# Sets Yuto-kun's expression
	##########################################################################################
	async def set_expression(self, expression):
		await self.reset_expression()

		self._logger.info(f"Setting expression to {expression}")
		if expression not in self._expression_hotkeys:
			self._logger.error(f"Expression {expression} not found in hotkeys")
			return

		request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "HotkeyTriggerRequest",
			"data": {
				"hotkeyID": self._expression_hotkeys.get(expression)
			}
		}
		await self._web_socket.send(json.dumps(request))
		await self._web_socket.recv()

	##########################################################################################
	# Print all hotkeys
	##########################################################################################
	async def print_all_hotkeys(self):
		request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "HotkeysInCurrentModelRequest",
			"data": {}
		}
		await self._web_socket.send(json.dumps(request))

		response = await self._web_socket.recv()
		json_response = json.loads(response)

		for hotkey in json_response.get("data").get("availableHotkeys"):
			self._logger.info(f"Hotkey: {hotkey}")

	##########################################################################################
	# Print all expressions
	##########################################################################################
	async def print_all_expressions(self):
		request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "ExpressionStateRequest",
			"data": {
				"details": True
			}
		}
		await self._web_socket.send(json.dumps(request))
		
		response = await self._web_socket.recv()
		json_response = json.loads(response)

		for expression in json_response.get("data").get("expressions"):
			self._logger.info(f"Expression: {expression}")
	
##########################################################################################
# Main test driver
##########################################################################################
async def main():
	URI = "ws://localhost:8001" # Default VTube Studio WebSocket address
	vtube_client = VTubeClient(URI)
	await vtube_client.authenticate_and_connect()
	await vtube_client.print_all_hotkeys()
	await vtube_client.print_all_expressions()

	await asyncio.sleep(10)

	await vtube_client.set_expression("happy")
	await asyncio.sleep(10)
	await vtube_client.set_expression("angry")
	await asyncio.sleep(10)
	await vtube_client.set_expression("confused")
	await asyncio.sleep(10)
	await vtube_client.set_expression("blush")
	


	await vtube_client.close_web_socket()

##### [NOTE]
# Runs this code if we start the program from this file
##########################################################################################
if __name__ == "__main__":
	asyncio.run(main())