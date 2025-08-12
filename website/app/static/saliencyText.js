
function displayWord(token, featureImportance, colorScale){
    let s = document.createElement('span')
    let color = colorScale(featureImportance)

    s.setAttribute("style", 'background-color:' + color)
    s.setAttribute("style", 'background-color:' + color)
    s.setAttribute("data-bs-toggle", "tooltip")
    s.setAttribute("data-bs-placement", "top")
    s.setAttribute("title", featureImportance)
    let node = document.createTextNode(token);
    s.appendChild(node)
    return s
}


function displayText(text, featureImportances, divId, highColor, minColor, ){
    console.log(divId)
    console.log(highColor)

    let colorScale = generateScale(highColor, minColor, featureImportances)
    let textP = document.getElementById(divId)
    text.map((token, i) => textP.appendChild(displayWord(token, featureImportances[i] ,colorScale)))
}


function generateScale(highColor, minColor, featureImportances){

    let minValue = Math.min(...featureImportances);
    let maxValue = Math.max(...featureImportances);
    console.log(minValue)
    console.log(maxValue)
    if (minValue >= 0){
        return chroma.scale(["FFF", highColor]).domain([0, maxValue]).classes(5)
    }
    return customScale(
        chroma.scale([minColor,"FFF"]).domain([minValue, 0]).classes(5),
        chroma.scale(["FFF", highColor]).domain([0, maxValue]).classes(5))
}

function customScale(negative, positive){
    return function(value){
        if (value<0){
            return negative(value)
        }else{
            return positive(value)
        }
    }
}
