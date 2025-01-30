##### [TODO]
# Figure out error handling for all the async stuff, cause it'll cause issues if
# tasks fail while the event loop moves on
#########################################################################################
import asyncio
import websockets
import json
from enum import Enum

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
        
    # Define expression states here:
    ##########################################################################################
    """
        self._expression_states = {
            "neutral": 
        }
    """
    
    ##########################################################################################
    # Closes websocket. Wrapped in async function so we can call asyncio create_task on it
    ##########################################################################################
    async def close_web_socket(self):
        if self._web_socket:
            await self._web_socket.close()

    ##########################################################################################
    # Creates a websocket and connects to VTube Studio
    ##########################################################################################
    async def authenticate_and_connect(self):
        if self._web_socket: # If we're already connected, no need to do it again
            return

        self._web_socket = await websockets.connect(self._uri)

        # json.dumps() turns a python dictionary into a json string
        # json.loads turns a json string into a python dictionary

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
        await self._web_socket.send(json.dumps(auth_request))

            # Receive the response
        auth_response = await self._web_socket.recv()
        auth_data = json.loads(auth_response)

            # Get the auth token from the response
        self._auth_token = auth_data.get("data").get("authenticationToken")

            # Send a connection request using the token        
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
        await self._web_socket.send(json.dumps(connect_request))

            # Receive the response
        connect_response = await self._web_socket.recv()
        print(json.loads(connect_response))

    ##########################################################################################
    # Get all expression states
    ##########################################################################################
    async def get_all_expression_states(self):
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
        print(json.loads(response))

##########################################################################################
# Main test driver
##########################################################################################
async def main():
    URI = "ws://localhost:8001" # Default VTube Studio WebSocket address
    vtube_client = VTubeClient(URI)
    await vtube_client.authenticate_and_connect()
    await vtube_client.get_all_expression_states()
    await vtube_client.close_web_socket()

##### [NOTE]
# Runs this code if we start the program from this file
##########################################################################################
if __name__ == "__main__":
    asyncio.run(main())