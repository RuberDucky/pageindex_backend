# PageIndex Backend (FastAPI)

This backend provides:
- Document upload from Swagger UI (`/docs`)
- Automatic PageIndex indexing and `doc_id` creation
- Question answering by `doc_id`
- Persistent conversation history with `conversation_id`

## End-to-End Flow

1. Upload a PDF/Markdown file to `POST /documents/upload`.
2. Receive `doc_id` in response.
3. Ask questions with `POST /chat/ask` using that `doc_id`.
4. Reuse the returned `conversation_id` for follow-up questions.
5. Fetch history with `GET /chat/history/{conversation_id}`.

## Environment

Create `.env` in this folder:

```env
OPENAI_API_KEY=your_key_here
```

## Run

Using uv:

```bash
uv sync
uv run fastapi dev main.py --host 127.0.0.1 --port 8000
```

Then open:
- Swagger UI: `http://127.0.0.1:8000/docs`

## API Endpoints

- `GET /health`
- `POST /documents/upload` (multipart file)
- `GET /documents`
- `GET /documents/{doc_id}`
- `POST /chat/ask`
- `GET /chat/history/{conversation_id}`
- `DELETE /chat/history/{conversation_id}`

## Example Ask Payload

```json
{
	"doc_id": "e6cb57bd-8054-4196-a490-57f26e97c3d8",
	"question": "Summarize key strengths in ML and computer vision",
	"conversation_id": null
}
```

For follow-up questions, pass the same `conversation_id` you received from the first answer.
