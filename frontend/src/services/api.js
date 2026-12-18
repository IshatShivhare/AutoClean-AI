/**
 * @file This file contains helper functions for making API calls to the backend.
 * It provides a simple interface for the frontend components to communicate
 * with the Flask server.
 */

/**
 * Pings the backend server to check for a connection.
 *
 * @async
 * @function pingBackend
 * @returns {Promise<object>} A promise that resolves to the JSON response from the backend.
 */
export async function pingBackend() {
  const res = await fetch('/');
  return res.json();
}
