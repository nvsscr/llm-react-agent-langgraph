from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import operator

load_dotenv()

@tool
def calculator(a: float, b: float, operation: str) -> str:
    """Useful for performing mathematical calculations.
    Operations: +, -, *, /, **
    """
    print("Tool has been called.")
    ops = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv, "**": operator.pow}
    
    if operation not in ops:
        return f"Error: Operation '{operation}' not supported. Use: +, -, *, /, **"
    
    try:
        result = ops[operation](a, b)
        return f"The result of {a} {operation} {b} is {result}"
    except ZeroDivisionError:
        return "Error: Cannot divide by zero"
    
@tool
def say_hello(name: str) -> str:
    """Useful for greeting a user"""
    print("Tool has been called.")
    return f"Hello {name}, I hope you are well today"

def main():
    model = ChatOpenAI(temperature=0)
    
    tools = [calculator, say_hello]
    agent_executor = create_react_agent(model, tools)
    
    print("Welcome! I'm your AI assistant. Type 'quit' to exit.")
    print("You can ask me to perform calculations or chat with me.")
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input == "quit":
            break
        
        print("\nAssistant: ", end="")
        for chunk in agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]}
        ):
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk["agent"]["messages"]:
                    print(message.content, end="")
        print()
        
if __name__ == "__main__":
    main()