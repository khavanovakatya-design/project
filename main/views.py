from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST
from .ocr import extract_receipt
from .models import Photo


def is_ajax(request):
    return request.headers.get("X-Requested-With") == "XMLHttpRequest"


def photo_to_dict(photo):
    return {
        "id": photo.pk,
        "name": photo.name,
        "url": photo.image.url,
        "delete_url": reverse("delete_photo", args=[photo.pk]),
    }


def index(request):
    if request.method == "POST":
        created = []
        for f in request.FILES.getlist("images"):
            if f.content_type and f.content_type.startswith("image/"):
                created.append(Photo.objects.create(image=f, name=f.name))
        if is_ajax(request):
            return JsonResponse({"photos": [photo_to_dict(p) for p in created]})
        return redirect("index")
    return render(request, "main/index.html", {"photos": Photo.objects.all()})


@require_POST
def delete_photo(request, pk):
    photo = get_object_or_404(Photo, pk=pk)
    photo.image.delete(save=False)
    photo.delete()
    if is_ajax(request):
        return JsonResponse({"ok": True})
    return redirect("index")


def _empty_result():
    return {
        "store": None,
        "date": None,
        "total": None,
        "error": None,
    }


@require_POST
def recognize(request):
    results = []
    ids = request.POST.getlist("ids")
    qs = Photo.objects.filter(pk__in=ids) if ids else Photo.objects.all()

    for photo in qs:
        result = _empty_result()
        try:
            data = extract_receipt(photo.image.path)
            result.update({
                "store": data.get("store"),
                "date": data.get("date"),
                "total": data.get("total"),
            })
        except Exception as e:
            result["error"] = str(e)
        results.append({"id": photo.pk, "name": photo.name, **result})

    return JsonResponse(
        {"results": results}, json_dumps_params={"ensure_ascii": False}
    )