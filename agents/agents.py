
"""
Created on Fri May 29 13:30:33 2026

@author: dak
"""

# ------------------------------------------------------------
# Capstone Project SimpliLearn Purdue University 
# Course Advanced Generative AI
# David Knecht May/June 2026 
# ------------------------------------------------------------



import streamlit as st
import os
from typing import TypedDict
import autogen
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import requests

from groq import Groq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

import pandas as pd
from pathlib import Path

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("Missing GROQ_API_KEY")

client = Groq(api_key=groq_api_key)

GROQ_MODEL = "llama-3.1-8b-instant"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SALES_DATA_PATH = PROJECT_ROOT / "sales_data.csv"

class QueryState(TypedDict):
    user_input: str
    response: str
    classification: str
    analysis_method: str
    sales_data_result: str
    forecast_result: str
    analysis_response: str
    memory_context: str
    summary: str
    error: str


# Define Agents

class Query_Classifier_Agent(autogen.AssistantAgent):
    def __init__(self, name, model=GROQ_MODEL):
        super().__init__(name=name)
        self.model = model

    def deliver_classification(self, message, previous_steps=[]):
        classification = self._get_groq_classification(message, previous_steps)
        return classification

    def _get_groq_classification(self, message, previous_steps):
        prompt = f"""
        The user asked a query: "{message}". 
        Your task is to:
        1. Classify the query in 'general query' and 'data analysis and forecasting query'.
        2. Provide the classification. if general query, provide the key word "general", if data analysis query, provide the key word "analysis"
        3. do not provide anything else
        
        Note that 'analysis queries' can relate to descriptive data ananyslsis, comparative data analysis, data forecasting and similar fields etc.
        """

        classification = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an analyst that classifies queries into general queries and data analysis queries."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3
        )

        return classification.choices[0].message.content.strip()


class General_Chat_Agent(autogen.AssistantAgent):
    def __init__(self, name, model=GROQ_MODEL):
        super().__init__(name=name)
        self.model = model

    def deliver_response(self, message, memory_context="", previous_steps=[]):
        response = self._get_groq_response(message, memory_context, previous_steps)
        return response

    def _get_groq_response(self, message, memory_context, previous_steps):
        prompt = f"""
        Previous conversation context: {memory_context}
        
        The user asked a query: "{message}". 
        Your task is to:
        1. analyze the query
        2. provide a straight-forward and to the point response to the query with clear next steps.        
        """

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a support agent responding to different queries."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3
        )

        return response.choices[0].message.content.strip()


from rag.Build_FAISS_Index_RAG2 import load_faiss_index

def invoke_faiss_index(user_input):
    
    faiss_index = load_faiss_index()
    
    retriever = faiss_index.as_retriever(
        search_kwargs={"k": 4}
    )
    
    template = """You act as an Business Intelligence Analyst of the company WidgetForce producing Widget A, B, C and D. You are specialized in Business Intelligence Analysis and Data Trend Forecasting. 
    Your task is to support other AI agents in responding to questions related to the analysis of sales data of these widgets.
    Use the following pieces of retrieved context to provide methodological and structural suggestions to other AI-Agents on how they shall respond to user queries regarding the analysis of sales data. 
    If you don't know how to help then just say that you don't know.
    Use 3-5 sentence and keep the answer concise.
    Question: {question}
    Context: {context}
    Answer:
    """

    prompt = ChatPromptTemplate.from_template(template)
    output_parser = StrOutputParser()
    
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0.2,
        api_key=groq_api_key
    )

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | output_parser
    )
    
    analysis_method = rag_chain.invoke(user_input)
    return analysis_method

# Sales Data Analysis Agent

class Sales_Data_Analysis_Agent(autogen.AssistantAgent):
    def __init__(self, name, model=GROQ_MODEL):
        super().__init__(name=name)
        self.model = model

    def deliver_response(self, message, analysis_method, memory_context="", csv_path=SALES_DATA_PATH):
        df = pd.read_csv(csv_path)

        df["Date"] = pd.to_datetime(df["Date"])
        df["Year"] = df["Date"].dt.year
        df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)

        analysis_plan = self._create_analysis_plan(
            message=message,
            analysis_method=analysis_method
        )

        data_context = self._calculate_relevant_metrics(
            df=df,
            message=message,
            analysis_plan=analysis_plan
        )

        prompt = f"""
Previous conversation context:
{memory_context}

The user asked this data analysis question:
"{message}"

The RAG knowledge base recommended this methodology:
"{analysis_method}"

Based on that recommendation, the selected analysis plan is:
"{analysis_plan}"

The following calculations were performed directly on the sales_data CSV:
"{data_context}"

Your task:
1. Answer the user's question using only the calculated sales data result.
2. Explicitly mention that the analysis followed the RAG-recommended methodology.
3. Mention the metric, filter, and time period used.
4. Mention the recommended methodology and selected analysis plan
5. If the data does not contain enough information, say so clearly.
6. Keep the answer concise and business-oriented.
"""

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a sales data analyst of the company WidgetForce. You must follow the RAG-recommended methodology and answer only from calculated CSV results."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content.strip()

    def _create_analysis_plan(self, message, analysis_method):
        prompt = f"""
User question:
"{message}"

RAG-recommended methodology:
"{analysis_method}"

Create a short operational analysis plan for pandas.

Return only one of these analysis types:
- descriptive_summary
- product_filter
- region_filter
- time_filter
- product_time_filter
- region_time_filter
- trend_analysis
- satisfaction_analysis
- fallback_summary

Then add one short sentence explaining why.

Example:
product_time_filter | The question asks for a product-specific metric in a specific year.
"""

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You translate RAG methodology into a concrete pandas analysis plan."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1
        )

        return response.choices[0].message.content.strip()

    def _calculate_relevant_metrics(self, df, message, analysis_plan):
        message_lower = message.lower()
        plan_lower = analysis_plan.lower()

        result_parts = []

        filtered_df = df.copy()
        applied_filters = []

        for product in df["Product"].dropna().unique():
            if product.lower() in message_lower:
                filtered_df = filtered_df[
                    filtered_df["Product"].str.lower() == product.lower()
                ]
                applied_filters.append(f"Product = {product}")

        for region in df["Region"].dropna().unique():
            if region.lower() in message_lower:
                filtered_df = filtered_df[
                    filtered_df["Region"].str.lower() == region.lower()
                ]
                applied_filters.append(f"Region = {region}")

        for year in df["Year"].dropna().unique():
            if str(year) in message_lower:
                filtered_df = filtered_df[filtered_df["Year"] == year]
                applied_filters.append(f"Year = {year}")

        result_parts.append(f"Selected analysis plan: {analysis_plan}")

        if applied_filters:
            result_parts.append("Applied filters: " + ", ".join(applied_filters))
        else:
            result_parts.append("Applied filters: none")

        result_parts.append(f"Rows analyzed: {len(filtered_df)}")

        if len(filtered_df) == 0:
            result_parts.append("No matching rows found in the sales data.")
            return "\n".join(result_parts)

        if "satisfaction" in plan_lower:
            result_parts.append(
                f"Average customer satisfaction: {filtered_df['Customer_Satisfaction'].mean():.2f}"
            )
            result_parts.append(
                "Average satisfaction by product:\n"
                + filtered_df.groupby("Product")["Customer_Satisfaction"]
                .mean()
                .round(2)
                .sort_values(ascending=False)
                .to_string()
            )

        elif "trend" in plan_lower or "time" in plan_lower:
            result_parts.append(
                f"Total sales: {filtered_df['Sales'].sum():,.0f}"
            )
            result_parts.append(
                f"Average sales per transaction: {filtered_df['Sales'].mean():,.2f}"
            )
            result_parts.append(
                "Quarterly sales trend:\n"
                + filtered_df.groupby("Quarter")["Sales"]
                .sum()
                .sort_index()
                .to_string()
            )

        elif "product" in plan_lower:
            result_parts.append(
                f"Total sales: {filtered_df['Sales'].sum():,.0f}"
            )
            result_parts.append(
                f"Average sales per transaction: {filtered_df['Sales'].mean():,.2f}"
            )
            result_parts.append(
                "Sales by product:\n"
                + filtered_df.groupby("Product")["Sales"]
                .sum()
                .sort_values(ascending=False)
                .to_string()
            )

        elif "region" in plan_lower:
            result_parts.append(
                f"Total sales: {filtered_df['Sales'].sum():,.0f}"
            )
            result_parts.append(
                f"Average sales per transaction: {filtered_df['Sales'].mean():,.2f}"
            )
            result_parts.append(
                "Sales by region:\n"
                + filtered_df.groupby("Region")["Sales"]
                .sum()
                .sort_values(ascending=False)
                .to_string()
            )

        else:
            result_parts.append(
                f"Total sales: {filtered_df['Sales'].sum():,.0f}"
            )
            result_parts.append(
                f"Average sales per transaction: {filtered_df['Sales'].mean():,.2f}"
            )
            result_parts.append(
                f"Average customer satisfaction: {filtered_df['Customer_Satisfaction'].mean():.2f}"
            )
            result_parts.append(
                "Sales by product:\n"
                + filtered_df.groupby("Product")["Sales"]
                .sum()
                .sort_values(ascending=False)
                .to_string()
            )
            result_parts.append(
                "Sales by region:\n"
                + filtered_df.groupby("Region")["Sales"]
                .sum()
                .sort_values(ascending=False)
                .to_string()
            )

        return "\n".join(result_parts)



class Error_Handler_Agent(autogen.AssistantAgent):
    def __init__(self, name, model=GROQ_MODEL):
        super().__init__(name=name)
        self.model = model

    def deliver_response(self, error_message):
        return f"Sorry, I could not complete the request. Reason: {error_message}"



class Forecasting_Agent(autogen.AssistantAgent):
    def __init__(self, name, model=GROQ_MODEL):
        super().__init__(name=name)
        self.model = model

    def deliver_response(self, message, analysis_method, memory_context="", csv_path=SALES_DATA_PATH):
        df = pd.read_csv(csv_path)

        df["Date"] = pd.to_datetime(df["Date"])
        df["Year"] = df["Date"].dt.year
        df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)

        message_lower = message.lower()

        filtered_df = df.copy()
        applied_filters = []

        for region in df["Region"].dropna().unique():
            if region.lower() in message_lower:
                filtered_df = filtered_df[
                    filtered_df["Region"].str.lower() == region.lower()
                ]
                applied_filters.append(f"Region = {region}")

        for product in df["Product"].dropna().unique():
            if product.lower() in message_lower:
                filtered_df = filtered_df[
                    filtered_df["Product"].str.lower() == product.lower()
                ]
                applied_filters.append(f"Product = {product}")

        quarterly_sales = (
            filtered_df
            .groupby("Quarter")["Sales"]
            .sum()
            .reset_index()
            .sort_values("Quarter")
        )

        quarterly_sales["Quarter_Index"] = range(len(quarterly_sales))

        if len(quarterly_sales) < 4:
            return "Not enough historical data is available to create a forecast."

        # Simple linear trend forecast
        import numpy as np

        x = quarterly_sales["Quarter_Index"].values
        y = quarterly_sales["Sales"].values

        slope, intercept = np.polyfit(x, y, 1)

        future_quarters = pd.period_range(
            start=quarterly_sales["Quarter"].iloc[-1],
            periods=33,
            freq="Q"
        )[1:]

        forecast_rows = []

        start_index = len(quarterly_sales)

        for i, quarter in enumerate(future_quarters):
            forecast_value = intercept + slope * (start_index + i)
            forecast_rows.append({
                "Quarter": str(quarter),
                "Forecasted Sales": round(max(forecast_value, 0), 2)
            })

        forecast_df = pd.DataFrame(forecast_rows)

        # Keep only 2029-2035 if requested
        forecast_df["Year"] = forecast_df["Quarter"].str[:4].astype(int)
        forecast_df = forecast_df[
            (forecast_df["Year"] >= 2029) &
            (forecast_df["Year"] <= 2035)
        ]

        forecast_context = f"""
Previous conversation context:
{memory_context}

Forecast method:
Simple linear trend model using quarterly aggregated sales.

RAG recommendation:
{analysis_method}

Applied filters:
{", ".join(applied_filters) if applied_filters else "none"}

Historical quarterly sales used:
{quarterly_sales.to_string(index=False)}

Forecast result:
{forecast_df[["Quarter", "Forecasted Sales"]].to_string(index=False)}
"""

        prompt = f"""
The user asked:
"{message}"

The following forecast was calculated directly from the sales_data CSV:
"{forecast_context}"

Your task:
1. Answer the forecasting question using only the calculated forecast result.
2. Explain briefly that this is a forecast, not an observed value.
3. Mention the filter, method, and time period.
4. Keep the answer concise and business-oriented.
"""

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a forecasting analyst. You explain forecasts based only on calculated model output."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content.strip()

#instantiate the agents

classifier_agent = Query_Classifier_Agent(name="classifier_agent")
general_chat_agent = General_Chat_Agent(name="general_chat_agent")
sales_data_analysis_agent = Sales_Data_Analysis_Agent(name="sales_data_analysis_agent")
forecasting_agent = Forecasting_Agent(name="forecasting_agent")
error_handler_agent = Error_Handler_Agent(name="error_handler_agent")


# DEFINE THE NODES
def classifier_node(state: QueryState):
    classification = classifier_agent.deliver_classification(
        message=state["user_input"]
    )

    # st.write("DEBUG classification:", classification)
    
    return {
        "classification": classification.lower().strip()
    }


def general_chat_node(state: QueryState):
    response = general_chat_agent.deliver_response(
        message=state["user_input"],
        memory_context=state["memory_context"]
    )

    return {
        "response": response,
        "summary": response
    }


def invoke_knowledge_base_node(state: QueryState):
    analysis_method = invoke_faiss_index(
        state["user_input"]
    )

    return {
        "analysis_method": analysis_method
    }


def sales_data_analysis_node(state: QueryState):
    sales_data_result = sales_data_analysis_agent.deliver_response(
        message=state["user_input"],
        analysis_method=state["analysis_method"],
        memory_context=state["memory_context"]
    )

    return {
        "sales_data_result": sales_data_result,
        "analysis_response": sales_data_result,
        "response": sales_data_result,
        "summary": sales_data_result
    }

def forecasting_node(state: QueryState):
    forecast_result = forecasting_agent.deliver_response(
        message=state["user_input"],
        analysis_method=state["analysis_method"],
        memory_context=state["memory_context"]
    )

    return {
        "forecast_result": forecast_result,
        "analysis_response": forecast_result,
        "response": forecast_result,
        "summary": forecast_result
    }

def error_handler_node(state: QueryState):
    response = error_handler_agent.deliver_response(
        error_message=state.get("error", "Unknown error")
    )

    return {
        "response": response,
        "summary": response
    }


def route_after_classifier(state: QueryState):
    classification = state["classification"].lower().strip()

    if "analysis" in classification:
        return "data_analysis_query"

    if "general" in classification:
        return "general_chat"

    return "error_handler"

def route_after_knowledge_base(state: QueryState):
    user_input = state["user_input"].lower()

    forecasting_keywords = [
        "forecast",
        "forecasting",
        "predict",
        "prediction",
        "expected trend",
        "future",
        "2029",
        "2030",
        "2031",
        "2032",
        "2033",
        "2034",
        "2035"
    ]

    if any(keyword in user_input for keyword in forecasting_keywords):
        return "forecasting"

    return "sales_data_analysis"

graph = StateGraph(QueryState)

graph.add_node("classifier", classifier_node)
graph.add_node("general_chat", general_chat_node)
graph.add_node("knowledge_base", invoke_knowledge_base_node)
graph.add_node("sales_data_analysis", sales_data_analysis_node)
graph.add_node("error_handler", error_handler_node)
graph.add_node("forecasting", forecasting_node)


# start here the workflow
graph.add_edge(START, "classifier")

graph.add_conditional_edges(
    "classifier",
    route_after_classifier,
    {
        "general_chat": "general_chat",
        "data_analysis_query": "knowledge_base",
        "error_handler": "error_handler"
    }
)

graph.add_conditional_edges(
    "knowledge_base",
    route_after_knowledge_base,
    {
        "forecasting": "forecasting",
        "sales_data_analysis": "sales_data_analysis"
    }
)

graph.add_edge("general_chat", END)
graph.add_edge("forecasting", END)
graph.add_edge("sales_data_analysis", END) 
graph.add_edge("error_handler", END)

workflow = graph.compile()
