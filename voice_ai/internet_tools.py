import webbrowser
import requests


# ================= GOOGLE SEARCH =================

def google_search(query):

    url = f"https://www.google.com/search?q={query}"
    webbrowser.open(url)

    return f"Searching Google for {query}"


# ================= YOUTUBE SEARCH =================

def youtube_search(query):

    url = f"https://www.youtube.com/results?search_query={query}"
    webbrowser.open(url)

    return f"Searching YouTube for {query}"


# ================= WEATHER =================

def get_weather(city="Hyderabad"):

    try:
        url = f"https://wttr.in/{city}?format=3"
        response = requests.get(url)
        return response.text
    except:
        return "Unable to fetch weather"


# ================= NEWS =================

def get_news():

    try:
        url = "https://newsapi.org/v2/top-headlines?country=in&apiKey=YOUR_API_KEY"
        data = requests.get(url).json()

        headlines = []

        for article in data["articles"][:5]:
            headlines.append(article["title"])

        return "\n".join(headlines)

    except:
        return "News not available"
