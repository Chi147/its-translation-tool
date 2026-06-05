import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "LumiOpen/Llama-Poro-2-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.bfloat16,      # torch_dtype is deprecated in your version
    device_map="auto"          # better than "cuda"
)

text = """
Sitten lähdetään tutkimaan kameratekniikoita. Mitä kameroista täytyy ymmärtää, kun suunnittelee ja toteuttaa konen näköjärjestelmää?
Nyt on hyvä aloittaa siitä, että kameroiden tekniikka on ymmärtääkseni, että täytyy ymmärtää vähän jotain kuvasta. Periaatteessa asia on hyvin yksinkertainen. Me kaikki tunnetaan kuvat hyvin, kamerat on me nykyään tosi tuttuja, koska kaikki jatkuvasti ottaa kännykällä kuvia ja niin edespäin.
Konennäköjärjestelmä on hyvä muistaa.
Kuva on aina oikeastaan numeerinen esitys jostain fyysisestä kappaleesta, joka näkyy siinä kameran näkymässä.
Eli esimerkiksi tässä yhdessä sovelluksessa, missä me tehtiin näitä.
Tunnistettiin näitä suklaalevyjä. Tämä tehtiin erään toisen suklaalevyn kanssa, mutta me otettiin tähän esimerkki, kun siinä ei haluttu, että nämä näkyisivät. Me ollaan tehty nämä myöskin tällä ruotsalaisella suklaalevymirkillä ja sen takia nämäkin ovat näissä kuvissa mukana.
Esimerkiksi nämä suklaalevyt tässä, niin me nähdään hyvin, että tuossa on nyt luultavasti erillisiä suklaalevyjä, jotka on asetettu hyvin lähekkäin toisiinsa. Mitä me ei nähdä, on se, että esimerkiksi miten se suklaalevy toisella puolella näkyy.
Eli meidän täytyy aina ymmärtää kuvaa otettaessa, että kuva on vain yhdestä suunnasta otettu kokonaisuus. Paitsi sitten kun lähdetään puhumaan 3D-kuvista, niin sitten me mennään vähän erilaisiin asioihin, mutta me tehdään tämmöistä normaalia 2D-kuvausta, niin silloin se kuva on yhdestä suunnasta otettu kuvaus siitä meidän kohteesta.
Lähdetään miettimään kameran valintaa koneen näköjärjestelmään. Valitsemme kameran niin, että saamme siihen meidän tarkoitukseen mahdollisimman hyvä, käyttökelpoinen ja hankintaominaisuuksiltaan mahdollisimman soveltuva kamera.
Silloin valitaan sellainen kamera, joka antaa meille meidän kohteesta.
Tilaallisesti eli geometrisesti mahdollisimman tarkan kuvauksen.
Asiat, jotka siinä kuvassa näkyvät, ovat mahdollisimman selkeästi näkyvillä. Ne asiat, mitkä meitä kiinnostaa, ovat mahdollisimman selkeästi näkyvillä. Se muoto, joka sillä kohteella mahdollisesti on, niin se myöskin näkyy siinä riittävällä tavalla siinä kuvassa.
Examples of incomplete thoughts.
Toisaalta, jos väreillä ei ole meillä mitään merkitystä, niin silloin sen värimaailman kanssa ei tarvitse olla niin kauhean tarkkana. Ja varsinkin jos väreillä ei ole oikein merkitystä, niin koneen näyssä yleensä...
Examples of complete thoughts should end with...
Resolutio on mahdollisimman tarkka kuva.
Tarkoittaa nyt sitä, että ne asiat, jotka meitä kiinnostaa, esimerkiksi jos katsotaan tätä kuvaa tässä, niin jos meidän pitäisi lukea, mitä tuossa lukee,
Meidän täytyisi olla sellainen kamera, jonka kanssa tämä osa täällä näkyy mahdollisimman tarkasti.
Tai vastaavasti esimerkiksi tuossa kyltissä olevat asiat. Näkyykö se riittävän hyvin?
Tällaisia asioita meidän täytyy miettiä, kun me valitaan sitä kameraa ja esimerkiksi valitaan, että minkälainen resoluutio siinä kamerassa on hyvä olla.
Jos meitä ei kiinnosta muuta kuin esimerkiksi tämä marabuu teksti ja sitten vaikka tämän maun tai tätä makua kuvastava teksti, onko se sitten Digestive vai Schweizer Nööt vai Drum Crisp, niin kuin nämä esimerkit nyt vaikka tässä on, niin silloin ei meidän tarvitse välittää tuosta tai tästä. Me vaan valitaan kamera sille, että meillä näkyy tämä ja tämä mahdollisesti.
"""

messages = [
    {
        "role": "user",
        "content": f"Translate Finnish to English. Return only the translated text.\n\n{text}"
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True
).to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=1500,
    do_sample=False,
    pad_token_id=tokenizer.eos_token_id
)

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[-1]:],
    skip_special_tokens=True
)

print(response)