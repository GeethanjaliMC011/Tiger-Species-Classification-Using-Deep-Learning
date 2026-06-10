document.addEventListener("DOMContentLoaded", function() {
    const dataElem = document.getElementById("confData");
    const is_confident = dataElem.getAttribute("data-isconf") === "True";

    if (is_confident) {
        console.log("The model is confident.");
        document.getElementById("confData").style.display = "block";
    } else {
        console.log("The model is not confident.");
        document.getElementById("confData").style.display = "none";
    }
});
