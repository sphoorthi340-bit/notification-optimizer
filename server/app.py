"""
server/app.py - Official OpenEnv Server Wrapper
"""
from openenv.core.env_server import create_app
from .my_environment import NotificationEnvironment
if __package__ == "server":
    from models import NotificationAction, NotificationObservation
else:
    from ..models import NotificationAction, NotificationObservation

app = create_app(NotificationEnvironment, NotificationAction, NotificationObservation)

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()