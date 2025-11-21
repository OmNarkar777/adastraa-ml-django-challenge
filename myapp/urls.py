from django.urls import path
from . import views

urlpatterns = [
    path('', views.upload_view, name='upload'),
    path('download_predictions/', views.download_predictions, name='download'),
]
