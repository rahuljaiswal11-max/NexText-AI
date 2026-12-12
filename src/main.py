
from preprocessing import clean_text


def main():

    # Application heading
    print("================================")
    print("          NexText-AI")
    print("   Smart Text Analysis System")
    print("================================")

    # Take input from user
    message = input("\nEnter your text: ")

    # Validate empty input
    if not message.strip():
        print("\nError: Please enter some text!")
        return

    try:
        # Clean the input text
        result = clean_text(message)

        # Display results
        print("\n---------- RESULTS ----------")
        print("Original Text:", message)
        print("Cleaned Text:", result)
        print("-----------------------------")

    except TypeError as error:
        print("\nError:", error)


# Application entry point
if __name__ == "__main__":
    main()
