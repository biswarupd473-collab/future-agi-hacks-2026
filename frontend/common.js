// common.js
// Shared helper for the employer pages: sends the employer access token with every request.
// It exists so each page does not repeat token handling. The token is kept in this browser only.

// Fetch an employer API path. If the server answers 401, ask for the token once and try again.
async function employerFetch(path, options = {}) {
  const send = () => fetch(path, {
    ...options,
    headers: { ...(options.headers || {}), "X-Employer-Token": localStorage.getItem("employer_token") || "" },
  });
  let response = await send();
  if (response.status === 401) {
    const token = prompt("Enter the employer access token (EMPLOYER_TOKEN from the server settings):");
    if (token) {
      localStorage.setItem("employer_token", token.trim());
      response = await send();
    }
  }
  return response;
}

// Read a JSON reply and throw a readable error for failed requests.
async function employerJson(path, options = {}) {
  const response = await employerFetch(path, options);
  let data = {};
  try { data = await response.json(); } catch (e) { /* no JSON body */ }
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Something went wrong (" + response.status + ").");
  return data;
}

// Small DOM helper: create an element with text (always textContent, never innerHTML).
function h(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}
