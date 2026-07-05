/**
 * MovieRecom Autocomplete and Frontend Controller
 * 
 * Handles real-time search queries, manages keyboard navigation for suggestion lists,
 * debounces API calls, and links quick recommendation tag chips.
 */

(() => {
  const movieInput = document.getElementById("movie-input");
  const suggestionsList = document.getElementById("suggestions");
  if (!movieInput || !suggestionsList) return;

  let activeIndex = -1;
  let debounceTimeout = null;

  /**
   * Resets suggestions index and hides list element.
   */
  function resetSuggestions() {
    suggestionsList.innerHTML = "";
    suggestionsList.hidden = true;
    activeIndex = -1;
  }

  /**
   * Renders the fetched list of recommendations in the dropdown.
   */
  function renderSuggestions(titles) {
    suggestionsList.innerHTML = "";
    
    if (!titles.length) {
      resetSuggestions();
      return;
    }

    titles.forEach((title) => {
      const suggestionItem = document.createElement("li");
      suggestionItem.textContent = title;
      
      // On click, assign value and submit form
      suggestionItem.addEventListener("mousedown", (e) => {
        e.preventDefault();
        movieInput.value = title;
        resetSuggestions();
        movieInput.form.submit();
      });
      
      suggestionsList.appendChild(suggestionItem);
    });
    
    suggestionsList.hidden = false;
  }

  /**
   * Fetches matching titles from the MovieRecom REST autocomplete API.
   */
  async function queryAutocompleteAPI(query) {
    try {
      const response = await fetch(`/api/search/?q=${encodeURIComponent(query)}`);
      const data = await response.json();
      renderSuggestions(data.movies || []);
    } catch (err) {
      console.error("Autocomplete fetch error: ", err);
      resetSuggestions();
    }
  }

  // Monitor text input updates with input events
  movieInput.addEventListener("input", () => {
    const query = movieInput.value.trim();
    clearTimeout(debounceTimeout);
    
    if (query.length < 2) {
      resetSuggestions();
      return;
    }
    
    // Debounce to prevent API request spamming
    debounceTimeout = setTimeout(() => queryAutocompleteAPI(query), 150);
  });

  // Handle keyboard events (Arrow Keys, Escape, Enter) for accessibility
  movieInput.addEventListener("keydown", (e) => {
    const listItems = Array.from(suggestionsList.children);
    if (!listItems.length) return;

    if (e.key === "ArrowDown") {
      e.preventDefault();
      activeIndex = Math.min(activeIndex + 1, listItems.length - 1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      activeIndex = Math.max(activeIndex - 1, 0);
    } else if (e.key === "Enter" && activeIndex >= 0) {
      e.preventDefault();
      movieInput.value = listItems[activeIndex].textContent;
      resetSuggestions();
      movieInput.form.submit();
      return;
    } else if (e.key === "Escape") {
      resetSuggestions();
      return;
    } else {
      return;
    }

    // Toggle active CSS class for selected element
    listItems.forEach((element, idx) => {
      element.classList.toggle("active", idx === activeIndex);
      
      // Scroll into view if selected element overflows container
      if (idx === activeIndex) {
        element.scrollIntoView({ block: "nearest" });
      }
    });
  });

  // Hide suggestions if user clicks outside search input or container
  document.addEventListener("click", (e) => {
    if (!suggestionsList.contains(e.target) && e.target !== movieInput) {
      resetSuggestions();
    }
  });

  // Register interactive click handlers for home-page suggestion chips
  document.querySelectorAll(".chip[data-title]").forEach((chip) => {
    chip.addEventListener("click", () => {
      movieInput.value = chip.dataset.title;
      movieInput.form.submit();
    });
  });
})();
