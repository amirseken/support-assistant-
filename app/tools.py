
from langchain.tools import tool
from langgraph.types import interrupt

@tool
def get_order_status(order_id: str) -> str:
    """Get order status based on order id."""
    if order_id == '123':
        return 'shipped'
    elif order_id == '456':
        return 'processing'
    else:
        return 'not found'

@tool
def calculate_refund(price: float, discount_percent: float) -> str:
    """Calculate the refund for a discounted purchase: the price minus the discount.
    price is the original price. discount_percent is a number from 0 to 100, for example 20 for 20%."""

    decision = interrupt({"action": "refund", "price": price, "discount_percent": discount_percent})
    if decision != "approve":    
        return "Refund was not approved."

    
    amount = price * (1 - discount_percent / 100)
    return f"Refund approved: {amount:.2f}"

tools = [get_order_status, calculate_refund]