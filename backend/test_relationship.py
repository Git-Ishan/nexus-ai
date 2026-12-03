from app.database.connection import SessionLocal
from app.models.user import User
from app.models.document import Document

db = SessionLocal()

try:
    user = User(
        name="Test User",
        email="test@example.com"
    )

    document = Document(
        filename="report.pdf",
        file_path="uploads/report.pdf",
        owner=user
    )

    db.add(user)
    db.flush()

    print("User:", user.name)
    print("Documents:", [doc.filename for doc in user.documents])
    print("Document owner:", document.owner.name)

finally:
    db.rollback()
    db.close()