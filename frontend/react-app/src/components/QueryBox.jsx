import React, { useState } from 'react';

/**
 * QueryBox component renders a simple input field for user queries.
 * When the form is submitted it calls the provided onSubmit handler
 * with the query string.
 */
export default function QueryBox({ onSubmit }) {
  const [query, setQuery] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    onSubmit(query);
    setQuery('');
  };

  return (
    <form onSubmit={handleSubmit} className="query-box">
      <input
        type="text"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Ask a financial question…"
        className="query-input"
      />
      <button type="submit" className="query-button">Search</button>
    </form>
  );
}