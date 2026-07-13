from ML4BD_project.config import Config
from ML4BD_project.preprocessing import preprocess_chatbot_interactions

def main(config) -> None:

    preprocess_chatbot_interactions(config, True)

if __name__ == "__main__":
    main(Config())
