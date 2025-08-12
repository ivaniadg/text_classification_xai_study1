from data_handler import get_variables
from flask import Flask, render_template

app = Flask(__name__)

name_explanation = {('one_class', 'only_positive'): "Why prediction?",
                    ('more_than_one_class', 'only_positive'): "Why prediction? / Why another class?",
                    ('more_than_one_class', 'all'): "Why/Why not prediction? / Why/Why not another class?",
                    ('text', 'no_context'): "LLM",
                    ('text', 'with_context'): "LLM with context",
                    ('more_than_one_group', 'all'): "How was the prediction made?"
                    }

name_explanation = {'a': "Why prediction? using Integrated Gradients",
                    'b': "Why prediction? / Why another class? Integrated Gradients",
                    'c': "Why/Why not prediction? / Why/Why not another class? using Integrated Gradients",

                     'd':"Why prediction? using SHAP",
                     'e': "Why prediction? / Why another class? SHAP",
                     'f':  "Why/Why not prediction? / Why/Why not another class? using SHAP",

                     'g': ('text', 'no_context', 'integrated_gradients'),
                     'h': ('text', 'with_context', 'integrated_gradients'),

                     'i': ('text', 'no_context', "shap"),
                     'j': ('text', 'with_context', 'shap'),

                     'k': ('text', 'no_context', 'null'),
                     'l': ('text', 'with_context', 'null'),

                     'm': ('more_than_one_group', 'all', 'network_activations'),

                     }
explanations_dict = {'a': ('one_class', 'only_positive', 'integrated_gradients'),
                     'b': ('more_than_one_class', 'only_positive', 'integrated_gradients'),
                     'c': ('more_than_one_class', 'all', 'integrated_gradients'),

                     'd': ('one_class', 'only_positive', 'shap'),
                     'e': ('more_than_one_class', 'only_positive', 'shap'),
                     'f': ('more_than_one_class', 'all', 'shap'),

                     'g': ('text', 'no_context', 'integrated_gradients'),
                     'h': ('text', 'with_context', 'integrated_gradients'),

                     'i': ('text', 'no_context', "shap"),
                     'j': ('text', 'with_context', 'shap'),

                     'k': ('text', 'no_context', 'null'),
                     'l': ('text', 'with_context', 'null'),

                     'm': ('more_than_one_group', 'all', 'network_activations'),

                     }

scenarios = {
    "1": {
        'a': ('one_class', 'only_positive', 'shap', "182"),
        'b': ('more_than_one_class', 'only_positive', 'shap', "182"),
        'c': ('more_than_one_class', 'all', 'shap', "182"),
    },
    "2": {
        'a': ('one_class', 'only_positive', 'integrated_gradients', "33"),
        'b': ('one_class', 'only_positive', 'shap', "33"),
        'c': ('one_class', 'only_positive', 'integrated_gradients', "182"),
        'd': ('one_class', 'only_positive', 'shap', "182"),
    },

    "3": {
        'a': ('one_class', 'only_positive', 'shap', "78"),
        'b': ('text', 'no_context', "shap", "78"),
    },
    "4": {
        'a': ('text', 'with_context', 'null', "18"),
        'b': ('text', 'with_context', 'shap', "18"),
    },
    "5": {
        'a': ('more_than_one_group', 'all', 'network_activations', "40"),
        'b': ('more_than_one_class', 'only_positive', 'integrated_gradients', "40"),
        'c': ('more_than_one_class', 'all', 'integrated_gradients', "40"),
    },
    "6": {
        'a': ('text', 'no_context', "shap", "13739"),
        'b': ('more_than_one_class', 'only_positive', 'integrated_gradients', "619"),
        'c': ('one_class', 'only_positive', 'integrated_gradients', "3070"),
        'd': ('more_than_one_class', 'all', 'shap', "269"),
        'e': ('text', 'with_context', 'shap', "2"),
        'f': ('text', 'no_context', 'null', "242"),
        'g': ('text', 'no_context', 'integrated_gradients', "62"),
        'h': ('one_class', 'only_positive', 'shap', "471"),
        'i': ('text', 'with_context', 'null', "25"),
        'j': ('more_than_one_class', 'only_positive', 'shap', "731"),
        'k': ('text', 'with_context', 'integrated_gradients', "18510"),
        'l': ('more_than_one_group', 'all', 'network_activations', "4"),
        'm': ('more_than_one_class', 'all', 'integrated_gradients', "1"),
    }
}


@app.route('/test/<type_>/<doc_id>', methods=['GET'])
def test(type_, doc_id):
    template, data_type, fi = explanations_dict[type_]
    variables = get_variables(template, data_type, fi, doc_id)
    options = [{"name": k, "active": k == type_, "doc_id": doc_id} for k in sorted(explanations_dict.keys())]
    return render_template(f"_{template}.html", **variables, options=options, scenario='test')


@app.route('/explanation/<scenario>/<type_>', methods=['GET'])
def explanation(scenario, type_):
    explanation_strategies = scenarios[scenario]
    template, data_type, fi, doc_id = explanation_strategies[type_]
    variables = get_variables(template, data_type, fi, doc_id)
    options = [{"name": k, "active": k == type_, "doc_id": scenarios[scenario][k][-1]} for k in
               sorted(scenarios[scenario].keys())]
    return render_template(f"_{template}.html", **variables, options=options, scenario=scenario)


@app.route('/report', methods=["GET"])
def report():
    return render_template("report.html")

@app.route('/', methods=["GET"])
def index():
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
